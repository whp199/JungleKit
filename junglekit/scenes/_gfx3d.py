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
_EMPTY64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_F32_ZERO = F32(0.0)
_F32_ONE = F32(1.0)
_F32_HALF = F32(0.5)
_F32_EPS = F32(1e-7)
_F32_EPS6 = F32(1e-6)
_F32_EPS14 = F32(1e-14)

_DEF_LDIR_TUP = (0.45, 0.78, 0.43)
_DEF_LDIR_N = (
    0.45 / math.sqrt(0.45 * 0.45 + 0.78 * 0.78 + 0.43 * 0.43),
    0.78 / math.sqrt(0.45 * 0.45 + 0.78 * 0.78 + 0.43 * 0.43),
    0.43 / math.sqrt(0.45 * 0.45 + 0.78 * 0.78 + 0.43 * 0.43),
)
_DEF_LCOL_TUP = (1.0, 0.96, 0.90)
_DEF_ASKY_TUP = (0.28, 0.32, 0.42)
_DEF_AGND_TUP = (0.14, 0.12, 0.16)
_DEF_ASKY_TRI = (0.24, 0.28, 0.38)
_DEF_AGND_TRI = (0.10, 0.08, 0.12)

# Fast tiny LUTs (<6 KB total) for soft_splat Gaussian & volumetric beam radial falloff
_EXP_NEG_MAX = 3.75
_EXP_LUT_N = 1024
_EXP_LUT_SCALE = F32((_EXP_LUT_N - 1) / _EXP_NEG_MAX)
_EXP_NEG_LUT = np.exp(-np.linspace(0.0, _EXP_NEG_MAX, _EXP_LUT_N, dtype=F32))
_BEAM_RAD_N = 512
_BEAM_RAD_SCALE = F32(_BEAM_RAD_N - 1)
_BEAM_RAD_LUT = np.power(np.linspace(0.0, 1.0, _BEAM_RAD_N, dtype=F32), F32(1.6))

# -----------------------------------------------------------------------------
# Vector math helpers (lightweight, float32)
# -----------------------------------------------------------------------------
def _scatter_add_rgb(rgb_flat: np.ndarray, lin: np.ndarray, c_add: np.ndarray, unique: bool = False) -> None:
    """Fast additive RGB scatter: direct += when unique, bincount when large, add.at when small."""
    if unique:
        rgb_flat[lin] += c_add
    elif len(lin) >= 1500:
        hw = len(rgb_flat)
        rgb_flat[:, 0] += np.bincount(lin, weights=c_add[:, 0], minlength=hw)
        rgb_flat[:, 1] += np.bincount(lin, weights=c_add[:, 1], minlength=hw)
        rgb_flat[:, 2] += np.bincount(lin, weights=c_add[:, 2], minlength=hw)
    else:
        np.add.at(rgb_flat, lin, c_add)


def _max3(a: np.ndarray) -> np.ndarray:
    """Fast max over last axis of length 3 (avoids slow NumPy scalar axis=-1 reduction)."""
    return np.maximum(np.maximum(a[..., 0], a[..., 1]), a[..., 2])


def v3(x, y=None, z=None) -> np.ndarray:
    """Return a float32 (3,) vector from a sequence or three scalars."""
    if y is None:
        if type(x) is np.ndarray and x.dtype == F32 and x.shape == (3,):
            return x
        a = np.asarray(x, F32)
        return a if a.shape == (3,) else a.reshape(3)
    return np.array((x, y, z), F32)


def _xyz(v) -> tuple[float, float, float]:
    """Unpack any 3-element vector/sequence to plain Python floats."""
    if type(v) is tuple and len(v) == 3:
        return float(v[0]), float(v[1]), float(v[2])
    if type(v) is np.ndarray and v.ndim == 1:
        return float(v[0]), float(v[1]), float(v[2])
    a = np.asarray(v, F32).ravel()
    return float(a[0]), float(a[1]), float(a[2])


def _norm_xyz(v) -> tuple[float, float, float]:
    """Normalize a 3-element vector to unit Python floats without NumPy overhead."""
    if v is _DEF_LDIR_TUP:
        return _DEF_LDIR_N
    x, y, z = _xyz(v)
    n2 = x * x + y * y + z * z
    if abs(n2 - 1.0) < 1e-5:
        return x, y, z
    if n2 > 1e-14:
        inv = 1.0 / math.sqrt(n2)
        return x * inv, y * inv, z * inv
    return 0.0, 0.0, 0.0


def normalize3(v) -> np.ndarray:
    """Normalize a (3,) or (..., 3) float32 vector safely."""
    if type(v) is np.ndarray:
        if v.ndim == 1 and v.shape[0] == 3:
            x, y, z = float(v[0]), float(v[1]), float(v[2])
            n2 = x * x + y * y + z * z
            if v.dtype == F32 and abs(n2 - 1.0) < 1e-5:
                return v
            if n2 > 1e-14:
                inv = 1.0 / math.sqrt(n2)
                return np.array((x * inv, y * inv, z * inv), F32)
            return np.zeros(3, F32)
        a = v if v.dtype == F32 else v.astype(F32)
        a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
        n2 = a0 * a0 + a1 * a1 + a2 * a2
        inv = np.where(n2 > _F32_EPS14, _F32_ONE / np.sqrt(np.maximum(n2, _F32_EPS14)), _F32_ZERO)
        return a * inv[..., None]
    if isinstance(v, (tuple, list)) and len(v) == 3 and not isinstance(v[0], (tuple, list, np.ndarray)):
        x, y, z = float(v[0]), float(v[1]), float(v[2])
        n2 = x * x + y * y + z * z
        if n2 > 1e-14:
            inv = 1.0 / math.sqrt(n2)
            return np.array((x * inv, y * inv, z * inv), F32)
        return np.zeros(3, F32)
    a = np.asarray(v, F32)
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    n2 = a0 * a0 + a1 * a1 + a2 * a2
    inv = np.where(n2 > _F32_EPS14, _F32_ONE / np.sqrt(np.maximum(n2, _F32_EPS14)), _F32_ZERO)
    return a * inv[..., None]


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
        "_dd",
        "_xc_row",
        "_yc_col",
        "_R_cam",
        "_px",
        "_py",
        "_pz",
        "_rx",
        "_ry",
        "_rz",
        "_ux",
        "_uy",
        "_uz",
        "_fx",
        "_fy",
        "_fz",
        "_ff",
        "_fcx",
        "_fcy",
        "_fnear",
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
        self._fnear = self.near
        self._rays = None
        self._urays = None
        self._dd = None
        self._xc_row = None
        self._yc_col = None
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
        size_changed = False
        if W is not None:
            nw = max(1, int(W))
            if nw != self.W:
                self.W = nw
                size_changed = True
        if H is not None:
            nh = max(2, int(H))
            if nh != self.H:
                self.H = nh
                size_changed = True
        if size_changed:
            self._xc_row = None
            self._yc_col = None

        px, py, pz = float(self.pos[0]), float(self.pos[1]), float(self.pos[2])
        tx, ty, tz = float(self.target[0]), float(self.target[1]), float(self.target[2])
        wx, wy, wz = float(self.world_up[0]), float(self.world_up[1]), float(self.world_up[2])

        dx, dy, dz = tx - px, ty - py, tz - pz
        dn = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dn > 1e-6:
            inv_d = 1.0 / dn
            fx, fy, fz = dx * inv_d, dy * inv_d, dz * inv_d
        else:
            fx, fy, fz = 0.0, 0.0, -1.0

        # right = cross(fwd, ref_up)
        rx = fy * wz - fz * wy
        ry = fz * wx - fx * wz
        rz = fx * wy - fy * wx
        rn = math.sqrt(rx * rx + ry * ry + rz * rz)
        if rn < 1e-5:
            if abs(fz) < 0.9:
                ax, ay, az = 0.0, 0.0, 1.0
            else:
                ax, ay, az = 1.0, 0.0, 0.0
            rx = fy * az - fz * ay
            ry = fz * ax - fx * az
            rz = fx * ay - fy * ax
            rn = math.sqrt(rx * rx + ry * ry + rz * rz)
        inv_r = 1.0 / max(rn, 1e-6)
        rx, ry, rz = rx * inv_r, ry * inv_r, rz * inv_r

        # cam_up = cross(right, fwd)
        ux = ry * fz - rz * fy
        uy = rz * fx - rx * fz
        uz = rx * fy - ry * fx
        un = math.sqrt(ux * ux + uy * uy + uz * uz)
        if un > 1e-6:
            inv_u = 1.0 / un
            ux, uy, uz = ux * inv_u, uy * inv_u, uz * inv_u

        if abs(self.roll) > 1e-6:
            cr = math.cos(self.roll)
            sr = math.sin(self.roll)
            r2x, r2y, r2z = rx * cr + ux * sr, ry * cr + uy * sr, rz * cr + uz * sr
            u2x, u2y, u2z = -rx * sr + ux * cr, -ry * sr + uy * cr, -rz * sr + uz * cr
            rx, ry, rz = r2x, r2y, r2z
            ux, uy, uz = u2x, u2y, u2z

        self._px, self._py, self._pz = px, py, pz
        self._rx, self._ry, self._rz = rx, ry, rz
        self._ux, self._uy, self._uz = ux, uy, uz
        self._fx, self._fy, self._fz = fx, fy, fz
        self.fwd = np.array((fx, fy, fz), F32)
        self.right = np.array((rx, ry, rz), F32)
        self.up = np.array((ux, uy, uz), F32)
        self._R_cam = np.array(((rx, ux, fx), (ry, uy, fy), (rz, uz, fz)), F32)

        half_rad = math.radians(self.fov_deg) * 0.5
        ff = (0.5 * self.H) / max(math.tan(half_rad), 1e-4)
        fcx = 0.5 * self.W
        fcy = 0.5 * self.H
        self._ff = ff
        self._fcx = fcx
        self._fcy = fcy
        self._fnear = float(self.near)
        self.f = F32(ff)
        self.cx = F32(fcx)
        self.cy = F32(fcy)
        self._rays = None
        self._urays = None
        self._dd = None
        return self

    def _pt_to_cam(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Fast scalar world -> camera space transform returning plain Python floats."""
        dx = x - self._px
        dy = y - self._py
        dz = z - self._pz
        return (
            dx * self._rx + dy * self._ry + dz * self._rz,
            dx * self._ux + dy * self._uy + dz * self._uz,
            dx * self._fx + dy * self._fy + dz * self._fz,
        )

    def _world_to_cam_arr(self, pts_a: np.ndarray) -> np.ndarray:
        """Transform `(N, 3)` float32 world points -> `(N, 3)` camera-space array."""
        return (pts_a - self.pos) @ self._R_cam

    def world_to_cam(self, pts3d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform `(..., 3)` world points into `(xc, yc, zc)` camera space."""
        if type(pts3d) is np.ndarray:
            if pts3d.ndim == 1:
                dx = float(pts3d[0]) - self._px
                dy = float(pts3d[1]) - self._py
                dz = float(pts3d[2]) - self._pz
                return (
                    F32(dx * self._rx + dy * self._ry + dz * self._rz),
                    F32(dx * self._ux + dy * self._uy + dz * self._uz),
                    F32(dx * self._fx + dy * self._fy + dz * self._fz),
                )
            p = pts3d if pts3d.dtype == F32 else pts3d.astype(F32)
            c = (p - self.pos) @ self._R_cam
            return c[..., 0], c[..., 1], c[..., 2]
        if isinstance(pts3d, (tuple, list)) and len(pts3d) == 3 and not isinstance(pts3d[0], (tuple, list, np.ndarray)):
            dx = float(pts3d[0]) - self._px
            dy = float(pts3d[1]) - self._py
            dz = float(pts3d[2]) - self._pz
            return (
                F32(dx * self._rx + dy * self._ry + dz * self._rz),
                F32(dx * self._ux + dy * self._uy + dz * self._uz),
                F32(dx * self._fx + dy * self._fy + dz * self._fz),
            )
        p = np.asarray(pts3d, F32)
        if p.ndim == 1:
            dx = float(p[0]) - self._px
            dy = float(p[1]) - self._py
            dz = float(p[2]) - self._pz
            return (
                F32(dx * self._rx + dy * self._ry + dz * self._rz),
                F32(dx * self._ux + dy * self._uy + dz * self._uz),
                F32(dx * self._fx + dy * self._fy + dz * self._fz),
            )
        c = (p - self.pos) @ self._R_cam
        return c[..., 0], c[..., 1], c[..., 2]

    def project(self, pts3d, near: float | None = None):
        """Project `(..., 3)` world points -> `(sx, sy, depth, valid)`."""
        if (
            (type(pts3d) is np.ndarray and pts3d.ndim == 1)
            or (isinstance(pts3d, (tuple, list)) and len(pts3d) == 3 and not isinstance(pts3d[0], (tuple, list, np.ndarray)))
        ):
            dx = float(pts3d[0]) - self._px
            dy = float(pts3d[1]) - self._py
            dz = float(pts3d[2]) - self._pz
            xc = dx * self._rx + dy * self._ry + dz * self._rz
            yc = dx * self._ux + dy * self._uy + dz * self._uz
            zc = dx * self._fx + dy * self._fy + dz * self._fz
            nr = self._fnear if near is None else float(near)
            valid = zc > nr
            inv_z = self._ff / (zc if valid else nr)
            return F32(self._fcx + xc * inv_z), F32(self._fcy - yc * inv_z), F32(zc), np.bool_(valid)
        xc, yc, zc = self.world_to_cam(pts3d)
        nr = F32(self._fnear if near is None else near)
        valid = zc > nr
        f_inv_z = self.f / np.maximum(zc, nr)
        sx = self.cx + xc * f_inv_z
        sy = self.cy - yc * f_inv_z
        return sx, sy, zc, valid

    def pixel_radius(self, world_r, depth):
        """Convert world radius at given depth to screen pixel radius."""
        if isinstance(world_r, (int, float, np.floating)) and isinstance(depth, (int, float, np.floating)):
            d = float(depth)
            nr = self._fnear
            return F32(float(world_r) * self._ff / (d if d > nr else nr))
        return np.asarray(world_r, F32) * self.f / np.maximum(np.asarray(depth, F32), F32(self._fnear))

    def _pixel_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """Cached `(1, W)` and `(H, 1)` pixel center coordinate arrays."""
        if self._xc_row is None:
            self._xc_row = (np.arange(self.W, dtype=F32) + _F32_HALF)[None, :]
            self._yc_col = (np.arange(self.H, dtype=F32) + _F32_HALF)[:, None]
        return self._xc_row, self._yc_col

    def unnorm_rays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached unnormalized world-space rays `(dx, dy, dz)` where `t = depth_z`."""
        if self._urays is not None:
            return self._urays
        xc_row, yc_col = self._pixel_centers()
        inv_f = F32(1.0 / self._ff)
        x2 = (xc_row - self.cx) * inv_f
        y2 = (self.cy - yc_col) * inv_f
        dx = x2 * F32(self._rx) + y2 * F32(self._ux) + F32(self._fx)
        dy = x2 * F32(self._ry) + y2 * F32(self._uy) + F32(self._fy)
        dz = x2 * F32(self._rz) + y2 * F32(self._uz) + F32(self._fz)
        self._urays = (dx, dy, dz)
        return self._urays

    def _unnorm_rays_and_dd(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Cached `(dx, dy, dz, dd)` where `dd = dx*dx + dy*dy + dz*dz`."""
        dx, dy, dz = self.unnorm_rays()
        dd = self._dd
        if dd is None:
            dd = dx * dx + dy * dy + dz * dz
            self._dd = dd
        return dx, dy, dz, dd

    def ray_dirs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached unit world-space ray directions `(rx, ry, rz)` of shape `(H, W)`."""
        if self._rays is not None:
            return self._rays
        rx, ry, rz, dd = self._unnorm_rays_and_dd()
        inv_len = _F32_ONE / np.sqrt(dd)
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
            self.rgb.fill(_F32_ZERO)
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
class _CompiledLights(tuple):
    """Pre-unpacked tuple of `(lx, ly, lz, cr, cg, cb, inv_r2, inv_3r)` floats."""

    __slots__ = ()


def _compile_point_lights(point_lights):
    """Normalize point lights to `_CompiledLights` of pre-typed tuples for fast shading & culling."""
    if not point_lights:
        return ()
    if type(point_lights) is _CompiledLights:
        return point_lights
    out = []
    for pl in point_lights:
        if isinstance(pl, dict):
            lp, lc = pl["pos"], pl["color"]
            lr = max(float(pl.get("radius", 12.0)), 1e-3)
        else:
            lp, lc = pl[0], pl[1]
            lr = max(float(pl[2]) if len(pl) >= 3 else 12.0, 1e-3)
        lx, ly, lz = float(lp[0]), float(lp[1]), float(lp[2])
        out.append((
            F32(lx), F32(ly), F32(lz),
            F32(float(lc[0])), F32(float(lc[1])), F32(float(lc[2])),
            F32(1.0 / (lr * lr)), F32(1.0 / (lr * 3.0)),
            lx, ly, lz, lr * 3.0,
        ))
    return _CompiledLights(out)


def _cull_lights_sphere(clights, cx: float, cy: float, cz: float, obj_r: float):
    """Drop point lights whose 3*radius cutoff sphere cannot reach `(cx, cy, cz, obj_r)`."""
    if not clights:
        return clights
    kept = None
    for idx, cl in enumerate(clights):
        dx = cl[8] - cx
        dy = cl[9] - cy
        dz = cl[10] - cz
        lim = cl[11] + obj_r
        if dx * dx + dy * dy + dz * dz < lim * lim:
            if kept is not None:
                kept.append(cl)
        else:
            if kept is None:
                kept = list(clights[:idx])
    if kept is None:
        return clights
    return _CompiledLights(kept) if kept else ()


def _parse_point_lights(point_lights):
    """Normalize point light descriptors to list of (pos3, col3, rad)."""
    if not point_lights:
        return ()
    if type(point_lights) is _CompiledLights:
        return [
            (np.array((cl[8], cl[9], cl[10]), F32), np.array((float(cl[3]), float(cl[4]), float(cl[5])), F32), cl[11] / 3.0)
            for cl in point_lights
        ]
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


def _shade_xyz(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    albedo,
    cpx: float,
    cpy: float,
    cpz: float,
    ldx: float,
    ldy: float,
    ldz: float,
    lcr: float,
    lcg: float,
    lcb: float,
    asr: float,
    asg: float,
    asb: float,
    agr: float,
    agg: float,
    agb: float,
    clights,
    spec_strength: float,
    spec_power: float,
    emissive,
    em_scalar: float = 0.0,
    rim_strength: float = 0.0,
    rim_rgb: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Fast unrolled 1D shading (zero np.stack, zero np.linalg.norm, zero axis=-1 reductions).

    `albedo` is either a 3-float tuple `(ar, ag, ab)` for uniform surfaces (zero allocation!)
    or an `(N, 3)` float32 array for per-pixel textured/gradient surfaces.
    """
    n = len(px)
    hemi = _F32_HALF * (ny + _F32_ONE)
    # Accumulate diffuse irradiance across hemisphere + directional + point lights
    ndl = np.maximum(nx * F32(ldx) + ny * F32(ldy) + nz * F32(ldz), _F32_ZERO)
    f_lcr, f_lcg, f_lcb = F32(lcr), F32(lcg), F32(lcb)
    irr_r = F32(agr) + F32(asr - agr) * hemi + f_lcr * ndl
    irr_g = F32(agg) + F32(asg - agg) * hemi + f_lcg * ndl
    irr_b = F32(agb) + F32(asb - agb) * hemi + f_lcb * ndl

    if clights:
        f_018 = F32(0.18)
        f_082 = F32(0.82)
        for lx, ly, lz, cr, cg, cb, inv_r2, inv_3r, _, _, _, _ in clights:
            dvx = lx - px
            dvy = ly - py
            dvz = lz - pz
            d2 = dvx * dvx + dvy * dvy + dvz * dvz
            d = np.sqrt(d2 + _F32_EPS6)
            ndp = np.maximum((nx * dvx + ny * dvy + nz * dvz) / d, _F32_ZERO)
            w = (f_018 + f_082 * ndp) * (
                (_F32_ONE / (_F32_ONE + d2 * inv_r2))
                * np.maximum(_F32_ONE - d * inv_3r, _F32_ZERO)
            )
            irr_r += cr * w
            irr_g += cg * w
            irr_b += cb * w

    if em_scalar > 0.0:
        ems = F32(em_scalar)
        irr_r += ems
        irr_g += ems
        irr_b += ems

    if type(albedo) is tuple:
        ar, ag, ab = albedo
        lit_r = irr_r * F32(ar)
        lit_g = irr_g * F32(ag)
        lit_b = irr_b * F32(ab)
    else:
        lit_r = irr_r * albedo[:, 0]
        lit_g = irr_g * albedo[:, 1]
        lit_b = irr_b * albedo[:, 2]

    do_rim = (rim_strength > 0.0) and (rim_rgb is not None)
    do_spec = (spec_strength > 0.0) and bool((ndl > _F32_ZERO).any())
    if do_spec or do_rim:
        vdx = F32(cpx) - px
        vdy = F32(cpy) - py
        vdz = F32(cpz) - pz
        inv_vn = _F32_ONE / np.sqrt(vdx * vdx + vdy * vdy + vdz * vdz + F32(1e-12))
        vdx *= inv_vn
        vdy *= inv_vn
        vdz *= inv_vn

        if do_spec:
            hx = vdx + F32(ldx)
            hy = vdy + F32(ldy)
            hz = vdz + F32(ldz)
            hn = np.sqrt(hx * hx + hy * hy + hz * hz + F32(1e-12))
            ndh = np.maximum((nx * hx + ny * hy + nz * hz) / hn, _F32_ZERO)
            sp = (ndh ** F32(spec_power)) * F32(spec_strength)
            sp *= (ndl > _F32_ZERO)
            lit_r += f_lcr * sp
            lit_g += f_lcg * sp
            lit_b += f_lcb * sp

        if do_rim:
            ndv = np.minimum(np.maximum(nx * vdx + ny * vdy + nz * vdz, _F32_ZERO), _F32_ONE)
            rim = ((_F32_ONE - ndv) ** F32(2.2)) * F32(rim_strength)
            rr, rg, rb = rim_rgb
            lit_r += F32(rr) * rim
            lit_g += F32(rg) * rim
            lit_b += F32(rb) * rim

    out = np.empty((n, 3), F32)
    if emissive is None:
        out[:, 0] = lit_r
        out[:, 1] = lit_g
        out[:, 2] = lit_b
    elif type(emissive) is tuple:
        er, eg, eb = emissive
        out[:, 0] = lit_r + F32(er)
        out[:, 1] = lit_g + F32(eg)
        out[:, 2] = lit_b + F32(eb)
    else:
        out[:, 0] = lit_r + emissive[:, 0]
        out[:, 1] = lit_g + emissive[:, 1]
        out[:, 2] = lit_b + emissive[:, 2]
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
    clights = _compile_point_lights(point_lights)
    cpx, cpy, cpz = _xyz(cam_pos)
    ldx, ldy, ldz = _xyz(light_dir)
    lcr, lcg, lcb = _xyz(light_col)
    asr, asg, asb = _xyz(amb_sky)
    agr, agg, agb = _xyz(amb_gnd)
    em_in = emissive
    if em_in is not None and type(em_in) is np.ndarray and em_in.ndim == 1:
        em_in = _xyz(em_in)
    return _shade_xyz(
        centers[:, 0], centers[:, 1], centers[:, 2],
        normals[:, 0], normals[:, 1], normals[:, 2],
        albedo,
        cpx, cpy, cpz,
        ldx, ldy, ldz,
        lcr, lcg, lcb,
        asr, asg, asb,
        agr, agg, agb,
        clights,
        spec_strength, spec_power,
        em_in,
    )


def _clip_tris_near(
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    col: np.ndarray,
    mat: np.ndarray,
    near: float,
):
    """Clip camera-space triangles `(N, 3)` against `zc >= near`."""
    nr = F32(near)
    z0, z1, z2 = c0[:, 2], c1[:, 2], c2[:, 2]
    i0, i1, i2 = z0 >= nr, z1 >= nr, z2 >= nr

    # Fast common case: all triangles completely in front of near plane
    if i0.all() and i1.all() and i2.all():
        return c0, c1, c2, col, mat

    cnt = i0.astype(U8) + i1.astype(U8) + i2.astype(U8)
    keep_all = cnt == 3
    one_in = cnt == 1
    two_in = cnt == 2

    parts_c0 = []
    parts_c1 = []
    parts_c2 = []
    parts_col = []
    parts_mat = []

    if keep_all.any():
        parts_c0.append(c0[keep_all])
        parts_c1.append(c1[keep_all])
        parts_c2.append(c2[keep_all])
        parts_col.append(col[keep_all])
        parts_mat.append(mat[keep_all])

    if one_in.any():
        idx = one_in.nonzero()[0]
        a0, a1, a2 = c0[idx], c1[idx], c2[idx]
        m0, m1 = i0[idx], i1[idx]
        # Rotate each triangle so `va` is the single vertex inside (`z >= near`)
        m0_2 = m0[:, None]
        m1_2 = m1[:, None]
        va = np.where(m0_2, a0, np.where(m1_2, a1, a2))
        vb = np.where(m0_2, a1, np.where(m1_2, a2, a0))
        vc = np.where(m0_2, a2, np.where(m1_2, a0, a1))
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
        idx = two_in.nonzero()[0]
        a0, a1, a2 = c0[idx], c1[idx], c2[idx]
        o0, o1 = ~i0[idx], ~i1[idx]
        # Rotate so `vc` is the single vertex behind (`z < near`)
        o0_2 = o0[:, None]
        o1_2 = o1[:, None]
        va = np.where(o0_2, a1, np.where(o1_2, a2, a0))
        vb = np.where(o0_2, a2, np.where(o1_2, a0, a1))
        vc = np.where(o0_2, a0, np.where(o1_2, a1, a2))
        ta = (nr - va[:, 2]) / np.minimum(vc[:, 2] - va[:, 2], F32(-1e-6))
        tb = (nr - vb[:, 2]) / np.minimum(vc[:, 2] - vb[:, 2], F32(-1e-6))
        p_ac = va + ta[:, None] * (vc - va)
        p_bc = vb + tb[:, None] * (vc - vb)
        c_sub = col[idx]
        m_sub = mat[idx]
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
    verts_a = verts if (type(verts) is np.ndarray and verts.dtype == F32) else np.asarray(verts, F32)
    tris_a = tris if (type(tris) is np.ndarray and tris.dtype == I32) else np.asarray(tris, I32)
    if verts_a.size == 0 or tris_a.size == 0:
        return 0
    if tris_a.ndim == 1:
        tris_a = tris_a.reshape(-1, 3)
    T = len(tris_a)
    V = len(verts_a)

    i0, i1, i2 = tris_a[:, 0], tris_a[:, 1], tris_a[:, 2]

    # Transform vertices to camera space once (O(V)) via single matmul
    cam_v = cam._world_to_cam_arr(verts_a)
    c0, c1, c2 = cam_v[i0], cam_v[i1], cam_v[i2]

    # Quick reject triangles completely behind near plane
    nr = F32(cam._fnear)
    any_in = (c0[:, 2] > nr) | (c1[:, 2] > nr) | (c2[:, 2] > nr)
    if not any_in.any():
        return 0

    all_in = any_in.all()
    if all_in:
        c0s, c1s, c2s = c0, c1, c2
        v0s, v1s, v2s = verts_a[i0], verts_a[i1], verts_a[i2]
        sel = None
    else:
        sel = any_in.nonzero()[0]
        i0s, i1s, i2s = i0[sel], i1[sel], i2[sel]
        v0s, v1s, v2s = verts_a[i0s], verts_a[i1s], verts_a[i2s]
        c0s, c1s, c2s = c0[sel], c1[sel], c2[sel]

    # Compute normals (unrolled cross product -> faster than np.cross + np.linalg.norm)
    if normals is None:
        e1x = v1s[:, 0] - v0s[:, 0]
        e1y = v1s[:, 1] - v0s[:, 1]
        e1z = v1s[:, 2] - v0s[:, 2]
        e2x = v2s[:, 0] - v0s[:, 0]
        e2y = v2s[:, 1] - v0s[:, 1]
        e2z = v2s[:, 2] - v0s[:, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
    else:
        na = normals if (type(normals) is np.ndarray and normals.dtype == F32) else np.asarray(normals, F32)
        if len(na) == T:
            ns = na if sel is None else na[sel]
            nx, ny, nz = ns[:, 0], ns[:, 1], ns[:, 2]
        else:
            nr0 = na.ravel()
            m_len = T if sel is None else len(sel)
            nx = np.full(m_len, nr0[0], F32)
            ny = np.full(m_len, nr0[1], F32)
            nz = np.full(m_len, nr0[2], F32)
    n2 = nx * nx + ny * ny + nz * nz
    inv_n = np.where(n2 > _F32_EPS14, _F32_ONE / np.sqrt(np.maximum(n2, _F32_EPS14)), _F32_ZERO)
    nx = nx * inv_n
    ny = ny * inv_n
    nz = nz * inv_n

    # Triangle centers & backface test
    third = F32(1.0 / 3.0)
    cx_w = (v0s[:, 0] + v1s[:, 0] + v2s[:, 0]) * third
    cy_w = (v0s[:, 1] + v1s[:, 1] + v2s[:, 1]) * third
    cz_w = (v0s[:, 2] + v1s[:, 2] + v2s[:, 2]) * third
    facing = nx * (F32(cam._px) - cx_w) + ny * (F32(cam._py) - cy_w) + nz * (F32(cam._pz) - cz_w)

    if cull_back:
        front = facing > F32(-1e-4)
        if not front.any():
            return 0
        if not front.all():
            fidx = front.nonzero()[0]
            c0s, c1s, c2s = c0s[fidx], c1s[fidx], c2s[fidx]
            nx, ny, nz = nx[fidx], ny[fidx], nz[fidx]
            cx_w, cy_w, cz_w = cx_w[fidx], cy_w[fidx], cz_w[fidx]
            sel = fidx if sel is None else sel[fidx]
    else:
        flip = facing < _F32_ZERO
        if flip.any():
            sgn = np.where(flip, F32(-1.0), _F32_ONE)
            nx = nx * sgn
            ny = ny * sgn
            nz = nz * sgn

    n_rem = len(c0s)

    # Colors: (3,) or (T, 3) or (V, 3) — only gather for surviving triangles!
    col_a = colors if (type(colors) is np.ndarray and colors.dtype == F32) else np.asarray(colors, F32)
    if col_a.ndim == 1:
        albedo_s = (float(col_a[0]), float(col_a[1]), float(col_a[2]))
    elif len(col_a) == T:
        albedo_s = col_a if sel is None else col_a[sel]
    elif len(col_a) == V:
        if sel is None:
            albedo_s = (col_a[i0] + col_a[i1] + col_a[i2]) * third
        else:
            albedo_s = (col_a[i0[sel]] + col_a[i1[sel]] + col_a[i2[sel]]) * third
    else:
        albedo_s = (float(col_a[0, 0]), float(col_a[0, 1]), float(col_a[0, 2]))

    # Materials
    if np.ndim(mat_ids) == 0:
        mat_s = np.full(n_rem, int(mat_ids), U8)
    else:
        mat_a = mat_ids if (type(mat_ids) is np.ndarray and mat_ids.dtype == U8) else np.asarray(mat_ids, U8)
        if len(mat_a) != T:
            mat_a = np.resize(mat_a, T)
        mat_s = mat_a if sel is None else mat_a[sel]

    # Emissive
    em_s = None
    em_scalar = 0.0
    if emissive is not None:
        if isinstance(emissive, (int, float, np.floating)):
            em_scalar = float(emissive)
        else:
            ea = emissive if (type(emissive) is np.ndarray and emissive.dtype == F32) else np.asarray(emissive, F32)
            if ea.ndim == 0:
                em_scalar = float(ea)
            elif ea.ndim == 1 and ea.shape[0] == 3 and T != 3:
                em_s = (float(ea[0]), float(ea[1]), float(ea[2]))
            elif ea.ndim == 1 and ea.shape[0] == T:
                es = ea if sel is None else ea[sel]
                if type(albedo_s) is tuple:
                    em_s = np.empty((n_rem, 3), F32)
                    em_s[:, 0] = es * F32(albedo_s[0])
                    em_s[:, 1] = es * F32(albedo_s[1])
                    em_s[:, 2] = es * F32(albedo_s[2])
                else:
                    em_s = albedo_s * es[:, None]
            elif ea.ndim == 2 and ea.shape == (T, 3):
                em_s = ea if sel is None else ea[sel]
            else:
                er = ea.ravel()
                em_s = (float(er[0]), float(er[1]), float(er[2]))

    ldx, ldy, ldz = _norm_xyz(light_dir)
    lcr, lcg, lcb = _DEF_LCOL_TUP if light_col is _DEF_LCOL_TUP else _xyz(light_col)
    asr, asg, asb = _DEF_ASKY_TRI if amb_sky is _DEF_ASKY_TRI else _xyz(amb_sky)
    agr, agg, agb = _DEF_AGND_TRI if amb_gnd is _DEF_AGND_TRI else _xyz(amb_gnd)
    clights = _compile_point_lights(point_lights)

    lit_col = _shade_xyz(
        cx_w, cy_w, cz_w,
        nx, ny, nz,
        albedo_s,
        cam._px, cam._py, cam._pz,
        ldx, ldy, ldz,
        lcr, lcg, lcb,
        asr, asg, asb,
        agr, agg, agb,
        clights,
        spec_strength, spec_power,
        em_s,
        em_scalar=em_scalar,
    )

    # Near-plane clipping
    clipped = _clip_tris_near(c0s, c1s, c2s, lit_col, mat_s, cam._fnear)
    if clipped is None:
        return 0
    c0c, c1c, c2c, col_c, mat_c = clipped

    # Project clipped camera-space triangles to screen space
    W, H = fb.W, fb.H
    f, cx, cy = cam.f, cam.cx, cam.cy
    iz0 = _F32_ONE / c0c[:, 2]
    iz1 = _F32_ONE / c1c[:, 2]
    iz2 = _F32_ONE / c2c[:, 2]
    x0 = cx + f * c0c[:, 0] * iz0
    y0 = cy - f * c0c[:, 1] * iz0
    x1 = cx + f * c1c[:, 0] * iz1
    y1 = cy - f * c1c[:, 1] * iz1
    x2 = cx + f * c2c[:, 0] * iz2
    y2 = cy - f * c2c[:, 1] * iz2

    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    # Screen-space bbox clamped to framebuffer
    minx = np.minimum(np.minimum(x0, x1), x2)
    maxx = np.maximum(np.maximum(x0, x1), x2)
    miny = np.minimum(np.minimum(y0, y1), y2)
    maxy = np.maximum(np.maximum(y0, y1), y2)

    bx0 = np.minimum(np.maximum(np.floor(minx), _F32_ZERO), F32(W)).astype(I32)
    bx1 = np.minimum(np.maximum(np.ceil(maxx) - _F32_ONE, F32(-1.0)), F32(W - 1)).astype(I32)
    by0 = np.minimum(np.maximum(np.floor(miny), _F32_ZERO), F32(H)).astype(I32)
    by1 = np.minimum(np.maximum(np.ceil(maxy) - _F32_ONE, F32(-1.0)), F32(H - 1)).astype(I32)

    vis = (np.abs(area2) > F32(1e-3)) & (bx1 >= bx0) & (by1 >= by0)
    if not vis.any():
        return 0

    if not vis.all():
        idx = vis.nonzero()[0]
        x0, y0, iz0 = x0[idx], y0[idx], iz0[idx]
        x1, y1, iz1 = x1[idx], y1[idx], iz1[idx]
        x2, y2, iz2 = x2[idx], y2[idx], iz2[idx]
        inv_a = _F32_ONE / area2[idx]
        bx0, bx1, by0, by1 = bx0[idx], bx1[idx], by0[idx], by1[idx]
        col_c, mat_c = col_c[idx], mat_c[idx]
    else:
        inv_a = _F32_ONE / area2

    n_vis = len(x0)

    # Precompute linear edge equations + direct linear inv_z plane per triangle (once per tri):
    # w_k(px_i, py_i) = a_k * px_i + b_k * py_i + e_k  (with +0.5 pixel center baked in)
    a0 = (y1 - y2) * inv_a
    b0 = (x2 - x1) * inv_a
    e0 = (x1 * y2 - y1 * x2) * inv_a + _F32_HALF * (a0 + b0)
    a1 = (y2 - y0) * inv_a
    b1 = (x0 - x2) * inv_a
    e1 = (x2 * y0 - y2 * x0) * inv_a + _F32_HALF * (a1 + b1)
    a2 = -(a0 + a1)
    b2 = -(b0 + b1)
    e2 = _F32_ONE - e0 - e1

    diz0 = iz0 - iz2
    diz1 = iz1 - iz2
    iza = a0 * diz0 + a1 * diz1
    izb = b0 * diz0 + b1 * diz1
    izc = iz2 + e0 * diz0 + e1 * diz1

    # Analytic per-scanline x-span clipping: eliminates all empty AABB pixels and per-pixel w0/w1!
    nh = by1 - by0 + 1
    row_tot = int(nh.sum())
    if row_tot == 0:
        return 0
    r_tid = np.repeat(np.arange(n_vis, dtype=I32), nh)
    r_off = np.arange(row_tot, dtype=I32) - np.repeat(np.cumsum(nh, dtype=I32) - nh, nh)
    r_y = r_off + np.repeat(by0, nh)
    r_yf = r_y.astype(F32)

    lo = bx0[r_tid].astype(F32)
    hi = bx1[r_tid].astype(F32)
    neg_eps = F32(-1e-3)
    tiny = F32(1e-8)
    neg_tiny = F32(-1e-8)
    neg_one = F32(-1.0)

    # Precompute edge slopes (dx/dy) & intercepts ONCE per triangle (zero divisions per scanline!)
    for ak, bk, ek in ((a0, b0, e0), (a1, b1, e1), (a2, b2, e2)):
        pos_t = ak > tiny
        neg_t = ak < neg_tiny
        nz_t = pos_t | neg_t
        inv_ak = _F32_ONE / np.where(nz_t, ak, _F32_ONE)
        mk = -bk * inv_ak
        ck = (neg_eps - ek) * inv_ak
        xc = mk[r_tid] * r_yf + ck[r_tid]
        pos_r = pos_t[r_tid]
        neg_r = neg_t[r_tid]
        lo = np.where(pos_r, np.maximum(lo, np.ceil(xc)), lo)
        hi = np.where(neg_r, np.minimum(hi, np.floor(xc)), hi)
        if not nz_t.all():
            bad_r = (~pos_r) & (~neg_r) & ((bk[r_tid] * r_yf + ek[r_tid]) < neg_eps)
            if bad_r.any():
                hi = np.where(bad_r, neg_one, hi)

    sx0 = lo.astype(I32)
    sx1 = hi.astype(I32)
    valid_r = sx1 >= sx0
    if not valid_r.any():
        return 0
    if not valid_r.all():
        vr = valid_r.nonzero()[0]
        r_tid = r_tid[vr]
        r_y = r_y[vr]
        r_yf = r_yf[vr]
        sx0 = sx0[vr]
        sx1 = sx1[vr]

    r_nw = sx1 - sx0 + 1
    r_iza = iza[r_tid]
    r_iz0 = izb[r_tid] * r_yf + izc[r_tid] + r_iza * sx0.astype(F32)
    r_lin0 = r_y * W + sx0

    HW = H * W
    zflat = fb.zbuf.reshape(-1)
    rgb_flat = fb.rgb.reshape(-1, 3)
    mat_flat = fb.matbuf.reshape(-1)
    use_fog = fog_col is not None and fog_dist > 0.0
    fcol = v3(fog_col) if use_fog else None
    inv_fdist = F32(1.0 / max(fog_dist, 1e-3)) if use_fog else _F32_ZERO
    al = F32(max(0.0, min(1.0, float(alpha))))

    if fb._win64 is None or fb._win64.size != HW:
        fb._win64 = np.full(HW, _EMPTY64, np.uint64)
    win64 = fb._win64

    # Chunk only if total interior pixels exceed 220k (keeps peak RAM <4MB; single pass 99.9% of calls)
    cum_p = np.cumsum(r_nw, dtype=np.int64)
    total_pix = int(cum_p[-1])
    budget = 220000
    n_rows = len(r_nw)
    written = 0
    r_start = 0

    while r_start < n_rows:
        base_p = int(cum_p[r_start - 1]) if r_start > 0 else 0
        if total_pix - base_p <= budget:
            r_end = n_rows
        else:
            r_end = int(np.searchsorted(cum_p, base_p + budget, side="right"))
            if r_end <= r_start:
                r_end = r_start + 1

        if r_start == 0 and r_end == n_rows:
            rnw_s, rtid_s, riza_s, riz0_s, rlin0_s = r_nw, r_tid, r_iza, r_iz0, r_lin0
            pix_tot = total_pix
        else:
            rs = slice(r_start, r_end)
            rnw_s, rtid_s = r_nw[rs], r_tid[rs]
            riza_s, riz0_s, rlin0_s = r_iza[rs], r_iz0[rs], r_lin0[rs]
            pix_tot = int(cum_p[r_end - 1]) - base_p

        if pix_tot > 0:
            n_sub_r = len(rnw_s)
            p_rid = np.repeat(np.arange(n_sub_r, dtype=I32), rnw_s)
            p_off = np.arange(pix_tot, dtype=I32) - np.repeat(np.cumsum(rnw_s, dtype=I32) - rnw_s, rnw_s)
            lin = p_off + rlin0_s[p_rid]
            inv_z = p_off.astype(F32) * riza_s[p_rid] + riz0_s[p_rid]
            z = _F32_ONE / np.maximum(inv_z, _F32_EPS6)

            front_z = z < zflat[lin]
            if front_z.any():
                if not front_z.all():
                    fz = front_z.nonzero()[0]
                    lin = lin[fz]
                    z = z[fz]
                    tid_h = rtid_s[p_rid[fz]]
                else:
                    tid_h = rtid_s[p_rid]

                n_h = len(lin)
                if n_vis == 1 or n_h == 1:
                    touched = lin
                    z_win = z
                    tid_win = tid_h
                else:
                    # Resolve nearest triangle per pixel via sparse O(n_h) win64 reset (no full-screen fill!)
                    key = (z.view(np.uint32).astype(np.uint64) << np.uint64(24)) | np.arange(n_h, dtype=np.uint64)
                    np.minimum.at(win64, lin, key)
                    win_mask = win64[lin] == key
                    win64[lin] = _EMPTY64
                    if win_mask.all():
                        touched = lin
                        z_win = z
                        tid_win = tid_h
                    else:
                        w_idx = win_mask.nonzero()[0]
                        touched = lin[w_idx]
                        z_win = z[w_idx]
                        tid_win = tid_h[w_idx]

                c_win = col_c[tid_win]
                if use_fog:
                    ft = _F32_ONE - np.exp(-np.power(z_win * inv_fdist, F32(1.45)))
                    c_win = c_win + (fcol - c_win) * ft[:, None]

                if al >= F32(0.999):
                    rgb_flat[touched] = c_win
                    zflat[touched] = z_win
                    mat_flat[touched] = mat_c[tid_win]
                else:
                    rgb_flat[touched] = rgb_flat[touched] * (_F32_ONE - al) + c_win * al
                    if al >= _F32_HALF:
                        zflat[touched] = z_win
                        mat_flat[touched] = mat_c[tid_win]
                written += len(touched)

        r_start = r_end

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
        levels.append((eff, arr, np.clip(d2, _F32_ZERO, _F32_ONE)))
    effs = np.array([e for e, _, _ in levels], F32)
    cuts = ((effs[:-1] + effs[1:]) * _F32_HALF).astype(F32)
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
    k = np.log2(np.maximum(depth, F32(0.05)) * F32(20.0)) * F32(8000.0)
    return k.clip(_F32_ZERO, F32(131070.0)).astype(I32)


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
        """Stamp Z-buffered circular discs into `fb`."""
        if self._idbuf is None or self.H != fb.H or self.W != fb.W:
            self.resize(fb.H, fb.W)

        sx_a = np.atleast_1d(np.asarray(sx, F32)).ravel()
        sy_a = np.atleast_1d(np.asarray(sy, F32)).ravel()
        d_a = np.atleast_1d(np.asarray(depth, F32)).ravel()
        r_a = np.atleast_1d(np.asarray(rad_px, F32)).ravel()
        N = len(sx_a)
        if N == 0:
            return 0

        col_a = rgb_per_disc if (type(rgb_per_disc) is np.ndarray and rgb_per_disc.dtype == F32) else np.asarray(rgb_per_disc, F32)
        if col_a.ndim == 1:
            col_a = np.broadcast_to(col_a.reshape(1, 3), (N, 3))

        if np.ndim(mat_id) == 0:
            mat_scalar = int(mat_id)
            mat_a = None
        else:
            mat_scalar = -1
            mat_a = mat_id if (type(mat_id) is np.ndarray and mat_id.dtype == U8) else np.asarray(mat_id, U8).ravel()

        if np.ndim(alpha) == 0:
            al_scalar = max(0.0, min(1.0, float(alpha)))
            if al_scalar <= 0.01:
                return 0
            al_a = None
        else:
            al_a = np.asarray(alpha, F32).ravel().clip(_F32_ZERO, _F32_ONE)
            al_scalar = -1.0

        H, W, pad, Wp = self.H, self.W, self._pad, self._Wp
        r_clamped = np.minimum(r_a, F32(pad - 2))
        ok = (
            np.isfinite(sx_a)
            & np.isfinite(sy_a)
            & np.isfinite(d_a)
            & (d_a > F32(0.05))
            & (r_clamped > F32(0.12))
            & (sx_a + r_clamped >= _F32_ZERO)
            & (sx_a - r_clamped < F32(W))
            & (sy_a + r_clamped >= _F32_ZERO)
            & (sy_a - r_clamped < F32(H))
        )
        if al_a is not None:
            ok &= al_a > F32(0.01)
        if not ok.any():
            return 0

        if not ok.all():
            idx = ok.nonzero()[0]
            sx_a, sy_a, d_a, r_a = sx_a[idx], sy_a[idx], d_a[idx], r_clamped[idx]
            col_a = col_a[idx]
            if mat_a is not None:
                mat_a = mat_a[idx]
            if al_a is not None:
                al_a = al_a[idx]
        else:
            r_a = r_clamped

        if additive:
            return self._stamp_additive(fb, sx_a, sy_a, d_a, r_a, col_a, mat_a, mat_scalar, al_a, al_scalar, dome)

        written = 0
        n_tot = len(sx_a)
        idbuf = self._idbuf
        idv_full = idbuf.reshape(self._Hp, Wp)
        idv = idv_full[pad : pad + H, pad : pad + W]

        for b0 in range(0, n_tot, _DISC_MAX_BATCH):
            b1 = min(n_tot, b0 + _DISC_MAX_BATCH)
            bsx = sx_a[b0:b1]
            bsy = sy_a[b0:b1]
            bd = d_a[b0:b1]
            br = r_a[b0:b1]
            bcol = col_a[b0:b1]
            bmat = mat_a[b0:b1] if mat_a is not None else None
            bal = al_a[b0:b1] if al_a is not None else None
            nb = b1 - b0

            ix = np.rint(bsx - _F32_HALF).astype(I32)
            iy = np.rint(bsy - _F32_HALF).astype(I32)
            valid_c = (ix >= -pad) & (ix < W + pad) & (iy >= -pad) & (iy < H + pad)

            tiers = np.searchsorted(_STENCIL_CUTS, br).astype(I32)
            dkeys = (_depth_to_key(bd) << I32(_DISC_IDBITS)) | np.arange(nb, dtype=I32)

            idbuf.fill(_DISC_EMPTY)

            occ = np.bincount(tiers, minlength=len(_STENCIL_OFFS)).nonzero()[0]
            for t_idx in occ.tolist():
                sel = ((tiers == t_idx) & valid_c).nonzero()[0]
                if len(sel) == 0:
                    continue
                off = _STENCIL_OFFS[t_idx]
                px = (ix[sel, None] + pad) + off[None, :, 0]
                py = (iy[sel, None] + pad) + off[None, :, 1]
                inb = (px >= 0) & (px < Wp) & (py >= 0) & (py < self._Hp)
                if inb.all():
                    p = (py * Wp + px).ravel()
                    k = np.repeat(dkeys[sel], len(off))
                else:
                    yy, xx = np.nonzero(inb)
                    p = py[yy, xx] * Wp + px[yy, xx]
                    k = dkeys[sel[yy]]
                np.minimum.at(idbuf, p, k)

            hy, hx = np.nonzero(idv != _DISC_EMPTY)
            if len(hy) == 0:
                continue
            pid = idv[hy, hx] & _DISC_IDMASK
            z_hit = bd[pid]
            front = z_hit < fb.zbuf[hy, hx]
            if not front.any():
                continue
            if not front.all():
                fidx = front.nonzero()[0]
                hy, hx, pid, z_hit = hy[fidx], hx[fidx], pid[fidx], z_hit[fidx]

            c_hit = bcol[pid]
            if dome > 0.0:
                r_hit = np.maximum(br[pid], _F32_ONE)
                dx_d = hx.astype(F32) + _F32_HALF - bsx[pid]
                dy_d = hy.astype(F32) + _F32_HALF - bsy[pid]
                q = (dx_d * dx_d + dy_d * dy_d) / (r_hit * r_hit)
                c_hit = c_hit * (_F32_ONE - F32(dome) * np.minimum(q, _F32_ONE))[:, None]

            if bal is None and al_scalar >= 0.999:
                fb.rgb[hy, hx] = c_hit
                fb.zbuf[hy, hx] = z_hit
                fb.matbuf[hy, hx] = bmat[pid] if bmat is not None else U8(mat_scalar)
            else:
                if bal is not None:
                    a_hit = bal[pid]
                    a3 = a_hit[:, None]
                    fb.rgb[hy, hx] = fb.rgb[hy, hx] * (_F32_ONE - a3) + c_hit * a3
                    solid = a_hit >= _F32_HALF
                    if solid.any():
                        s_i = solid.nonzero()[0]
                        fb.zbuf[hy[s_i], hx[s_i]] = z_hit[s_i]
                        fb.matbuf[hy[s_i], hx[s_i]] = bmat[pid[s_i]] if bmat is not None else U8(mat_scalar)
                else:
                    al_f = F32(al_scalar)
                    fb.rgb[hy, hx] = fb.rgb[hy, hx] * (_F32_ONE - al_f) + c_hit * al_f
                    if al_scalar >= 0.5:
                        fb.zbuf[hy, hx] = z_hit
                        fb.matbuf[hy, hx] = bmat[pid] if bmat is not None else U8(mat_scalar)
            written += len(hy)

        return written

    def _stamp_additive(self, fb, sx, sy, depth, rad, col, mat_a, mat_scalar, al_a, al_scalar, dome) -> int:
        H, W = fb.H, fb.W
        ix = np.rint(sx - _F32_HALF).astype(I32)
        iy = np.rint(sy - _F32_HALF).astype(I32)
        tiers = np.searchsorted(_STENCIL_CUTS, rad).astype(I32)
        rgb_flat = fb.rgb.reshape(-1, 3)
        zflat = fb.zbuf.reshape(-1)
        mat_flat = fb.matbuf.reshape(-1)
        written = 0

        occ = np.bincount(tiers, minlength=len(_STENCIL_OFFS)).nonzero()[0]
        for t_idx in occ.tolist():
            sel = (tiers == t_idx).nonzero()[0]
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
            if not front.all():
                f_i = front.nonzero()[0]
                lin = lin[f_i]
                s_di = s_di[f_i]
                oi_f = oi[f_i]
            else:
                oi_f = oi

            w = (_F32_ONE - F32(dome) * r2[oi_f]) if dome > 0.0 else _F32_ONE
            if al_a is not None:
                w = w * al_a[s_di]
            elif al_scalar < 0.999:
                w = w * F32(al_scalar)
            add_c = col[s_di] * (w[:, None] if np.ndim(w) > 0 else F32(w))
            _scatter_add_rgb(rgb_flat, lin, add_c, unique=(len(sel) == 1))
            if mat_a is not None or mat_scalar >= 0:
                bright = _max3(add_c) > F32(0.18)
                if bright.any():
                    b_i = bright.nonzero()[0]
                    mat_flat[lin[b_i]] = mat_a[s_di[b_i]] if mat_a is not None else U8(mat_scalar)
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
        H, W = fb.H, fb.W
        # Fast scalar single-particle path (also handles 1-element arrays!)
        is_single = (
            isinstance(sx, (int, float, np.floating, np.integer))
            or (type(sx) is np.ndarray and (sx.ndim == 0 or sx.size == 1))
        )
        if is_single:
            sxf = float(sx.item() if type(sx) is np.ndarray else sx)
            syf = float(sy.item() if type(sy) is np.ndarray else sy)
            df = float(depth.item() if type(depth) is np.ndarray else depth)
            rf = float(rad_px.item() if type(rad_px) is np.ndarray else rad_px)
            if not (math.isfinite(sxf) and math.isfinite(syf) and math.isfinite(df) and df > 0.05):
                return 0
            rf = 0.15 if rf < 0.15 else (16.0 if rf > 16.0 else rf)
            r2_chk = rf * 2.0
            if sxf + r2_chk < 0.0 or sxf - r2_chk >= W or syf + r2_chk < 0.0 or syf - r2_chk >= H:
                return 0
            cr, cg, cb = _xyz(rgb_per_disc)
            if rf <= 1.2:
                x = sxf - 0.5
                y = syf - 0.5
                x0 = math.floor(x)
                y0 = math.floor(y)
                fx = x - x0
                fy = y - y0
                gain = min(rf * rf * 1.4, 1.0)
                wxs = (1.0 - fx, fx)
                wys = ((1.0 - fy) * gain, fy * gain)
                zbuf = fb.zbuf
                rgb = fb.rgb
                matbuf = fb.matbuf
                written = 0
                df_test = df - 0.15
                cmax = max(cr, cg, cb)
                for dy_i in (0, 1):
                    yy = y0 + dy_i
                    if 0 <= yy < H:
                        wy_v = wys[dy_i]
                        for dx_i in (0, 1):
                            xx = x0 + dx_i
                            if 0 <= xx < W:
                                if depth_test and df_test >= float(zbuf[yy, xx]):
                                    continue
                                wt = wy_v * wxs[dx_i]
                                if additive:
                                    rgb[yy, xx, 0] += cr * wt
                                    rgb[yy, xx, 1] += cg * wt
                                    rgb[yy, xx, 2] += cb * wt
                                else:
                                    a = min(max(wt, 0.0), 1.0)
                                    ia = 1.0 - a
                                    rgb[yy, xx, 0] = rgb[yy, xx, 0] * ia + cr * wt
                                    rgb[yy, xx, 1] = rgb[yy, xx, 1] * ia + cg * wt
                                    rgb[yy, xx, 2] = rgb[yy, xx, 2] * ia + cb * wt
                                if mat_id is not None and cmax * wt > 0.16:
                                    matbuf[yy, xx] = U8(mat_id)
                                written += 1
                return written
            # Single large glow: direct 2D slice bbox (no np.add.at, no stencil tier lookup!)
            r_eff = min(rf * 1.8, 21.0)
            x0 = max(0, int(math.floor(sxf - r_eff)))
            x1 = min(W - 1, int(math.ceil(sxf + r_eff)))
            y0 = max(0, int(math.floor(syf - r_eff)))
            y1 = min(H - 1, int(math.ceil(syf + r_eff)))
            if x1 < x0 or y1 < y0:
                return 0
            xs = (np.arange(x0, x1 + 1, dtype=F32) + _F32_HALF - F32(sxf))[None, :]
            ys = (np.arange(y0, y1 + 1, dtype=F32) + _F32_HALF - F32(syf))[:, None]
            dist2 = xs * xs + ys * ys
            re2 = max(r_eff * r_eff, 1.0)
            sig2 = max(rf * rf * 0.68, 0.25)
            d2_lim = F32(min(re2, sig2 * 3.70))
            cand = dist2 < d2_lim
            if depth_test:
                cand &= F32(df - 0.25) < fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]
            if not cand.any():
                return 0
            cy, cx = np.nonzero(cand)
            d2_c = dist2[cy, cx]
            edge_t = _F32_ONE - d2_c * F32(1.0 / re2)
            ex_i = (d2_c * F32(float(_EXP_LUT_SCALE) / sig2) + _F32_HALF).astype(I32)
            wt_c = _EXP_NEG_LUT[np.minimum(ex_i, _EXP_LUT_N - 1)] * edge_t
            keep = wt_c > F32(0.025)
            if not keep.any():
                return 0
            if not keep.all():
                ki = keep.nonzero()[0]
                cy, cx, wt_c = cy[ki], cx[ki], wt_c[ki]
            rgb_sub = fb.rgb[y0 : y1 + 1, x0 : x1 + 1]
            c_add = np.empty((len(wt_c), 3), F32)
            c_add[:, 0] = F32(cr) * wt_c
            c_add[:, 1] = F32(cg) * wt_c
            c_add[:, 2] = F32(cb) * wt_c
            if additive:
                rgb_sub[cy, cx] += c_add
            else:
                a = np.minimum(wt_c, _F32_ONE)[:, None]
                rgb_sub[cy, cx] = rgb_sub[cy, cx] * (_F32_ONE - a) + c_add
            if mat_id is not None:
                cmax = max(cr, cg, cb)
                if cmax > 0.0:
                    hi = wt_c > F32(0.22 / cmax)
                    if hi.any():
                        fb.matbuf[y0 : y1 + 1, x0 : x1 + 1][cy[hi], cx[hi]] = U8(mat_id)
            return len(wt_c)

        sx_a = np.atleast_1d(np.asarray(sx, F32)).ravel()
        sy_a = np.atleast_1d(np.asarray(sy, F32)).ravel()
        d_a = np.atleast_1d(np.asarray(depth, F32)).ravel()
        r_a = np.atleast_1d(np.asarray(rad_px, F32)).ravel()
        N = len(sx_a)
        if N == 0:
            return 0

        col_a = rgb_per_disc if (type(rgb_per_disc) is np.ndarray and rgb_per_disc.dtype == F32) else np.asarray(rgb_per_disc, F32)
        if col_a.ndim == 1:
            col_a = np.broadcast_to(col_a.reshape(1, 3), (N, 3))

        r_clamped = r_a.clip(F32(0.15), F32(16.0))
        r2c = r_clamped * F32(2.0)
        ok = (
            np.isfinite(sx_a)
            & np.isfinite(sy_a)
            & np.isfinite(d_a)
            & (d_a > F32(0.05))
            & (sx_a + r2c >= _F32_ZERO)
            & (sx_a - r2c < F32(W))
            & (sy_a + r2c >= _F32_ZERO)
            & (sy_a - r2c < F32(H))
        )
        if not ok.any():
            return 0
        if not ok.all():
            idx = ok.nonzero()[0]
            sx_a, sy_a, d_a, r_a, col_a = sx_a[idx], sy_a[idx], d_a[idx], r_clamped[idx], col_a[idx]
        else:
            r_a = r_clamped

        rgb_flat = fb.rgb.reshape(-1, 3)
        zflat = fb.zbuf.reshape(-1)
        mat_flat = fb.matbuf.reshape(-1)
        written = 0

        # Small particles (r <= 1.2): ultra-smooth 2x2 bilinear splat (zero pixel-pop!)
        small = r_a <= F32(1.2)
        if small.any():
            all_small = small.all()
            if all_small:
                s_sx, s_sy, s_d, s_r, s_col = sx_a, sy_a, d_a, r_a, col_a
            else:
                si = small.nonzero()[0]
                s_sx, s_sy, s_d, s_r, s_col = sx_a[si], sy_a[si], d_a[si], r_a[si], col_a[si]
            x = s_sx - _F32_HALF
            y = s_sy - _F32_HALF
            x0 = np.floor(x).astype(I32)
            y0 = np.floor(y).astype(I32)
            fx = x - x0.astype(F32)
            fy = y - y0.astype(F32)
            area_gain = np.minimum(s_r * s_r * F32(1.4), _F32_ONE)
            wxs = (_F32_ONE - fx, fx)
            wys = ((_F32_ONE - fy) * area_gain, fy * area_gain)
            s_cmax = _max3(s_col) if mat_id is not None else None
            for dy in (0, 1):
                yy = y0 + dy
                vy = (yy >= 0) & (yy < H)
                if not vy.any():
                    continue
                wy_d = wys[dy]
                for dx in (0, 1):
                    xx = x0 + dx
                    m = vy & (xx >= 0) & (xx < W)
                    if not m.any():
                        continue
                    mi = m.nonzero()[0]
                    lin = yy[mi] * W + xx[mi]
                    if depth_test:
                        ft = s_d[mi] < zflat[lin] + F32(0.15)
                        if not ft.any():
                            continue
                        if not ft.all():
                            fi = ft.nonzero()[0]
                            mi = mi[fi]
                            lin = lin[fi]
                    wt_1d = wy_d[mi] * wxs[dx][mi]
                    c_add = s_col[mi] * wt_1d[:, None]
                    if additive:
                        _scatter_add_rgb(rgb_flat, lin, c_add, unique=(len(lin) == 1))
                    else:
                        a = np.minimum(np.maximum(wt_1d, _F32_ZERO), _F32_ONE)[:, None]
                        rgb_flat[lin] = rgb_flat[lin] * (_F32_ONE - a) + c_add
                    if s_cmax is not None:
                        hi = (s_cmax[mi] * wt_1d) > F32(0.16)
                        if hi.any():
                            mat_flat[lin[hi]] = U8(mat_id)
                    written += len(lin)

        # Larger soft glows (r > 1.2): smooth Gaussian falloff stencil
        large = ~small
        if large.any():
            li = large.nonzero()[0]
            ix = np.rint(sx_a[li] - _F32_HALF).astype(I32)
            iy = np.rint(sy_a[li] - _F32_HALF).astype(I32)
            r_eff = np.minimum(r_a[li] * F32(1.8), F32(21.0))
            re2_all = np.maximum(r_eff * r_eff, _F32_ONE)
            sig2_all = np.maximum(r_a[li] * r_a[li] * F32(0.68), F32(0.25))
            inv_re2_all = _F32_ONE / re2_all
            inv_sig2_all = _F32_ONE / sig2_all
            d2_lim_all = np.minimum(re2_all, sig2_all * F32(3.70))
            tiers = np.searchsorted(_STENCIL_CUTS, r_eff).astype(I32)
            occ = np.bincount(tiers, minlength=len(_STENCIL_OFFS)).nonzero()[0]
            for t_idx in occ.tolist():
                sel = (tiers == t_idx).nonzero()[0]
                off = _STENCIL_OFFS[t_idx]
                px = ix[sel, None] + off[None, :, 0]
                py = iy[sel, None] + off[None, :, 1]
                inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                if not inb.any():
                    continue
                if inb.all():
                    px_1d = px.ravel()
                    py_1d = py.ravel()
                    s_sel = np.repeat(sel, len(off))
                else:
                    di, oi = np.nonzero(inb)
                    px_1d = px[di, oi]
                    py_1d = py[di, oi]
                    s_sel = sel[di]
                s_li = li[s_sel]
                lin = py_1d * W + px_1d
                if depth_test:
                    ft = d_a[s_li] < zflat[lin] + F32(0.25)
                    if not ft.any():
                        continue
                    if not ft.all():
                        fi = ft.nonzero()[0]
                        lin = lin[fi]
                        s_li = s_li[fi]
                        s_sel = s_sel[fi]
                        px_1d = px_1d[fi]
                        py_1d = py_1d[fi]

                dx_g = px_1d.astype(F32) + (_F32_HALF - sx_a[s_li])
                dy_g = py_1d.astype(F32) + (_F32_HALF - sy_a[s_li])
                dist2 = dx_g * dx_g + dy_g * dy_g
                m_r = dist2 < d2_lim_all[s_sel]
                if not m_r.any():
                    continue
                if not m_r.all():
                    mi_r = m_r.nonzero()[0]
                    dist2 = dist2[mi_r]
                    lin = lin[mi_r]
                    s_sel = s_sel[mi_r]
                    s_li = s_li[mi_r]
                edge_t = _F32_ONE - dist2 * inv_re2_all[s_sel]
                ex_i = (dist2 * (inv_sig2_all[s_sel] * _EXP_LUT_SCALE) + _F32_HALF).astype(I32)
                wt = _EXP_NEG_LUT[np.minimum(ex_i, _EXP_LUT_N - 1)] * edge_t
                keep = wt > F32(0.025)
                if not keep.any():
                    continue
                if not keep.all():
                    ki = keep.nonzero()[0]
                    lin = lin[ki]
                    wt_k = wt[ki][:, None]
                    c_add = col_a[s_li[ki]] * wt_k
                else:
                    wt_k = wt[:, None]
                    c_add = col_a[s_li] * wt_k
                if additive:
                    _scatter_add_rgb(rgb_flat, lin, c_add, unique=(len(sel) == 1))
                else:
                    a = np.minimum(np.maximum(wt_k, _F32_ZERO), _F32_ONE)
                    rgb_flat[lin] = rgb_flat[lin] * (_F32_ONE - a) + c_add
                if mat_id is not None:
                    hi = _max3(c_add) > F32(0.22)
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
    cx0, cy0, cz0 = _xyz(center)
    if isinstance(radii, (int, float, np.floating, np.integer)) or (type(radii) is np.ndarray and radii.ndim == 0):
        r0 = max(float(radii), 1e-4)
        rx = ry = rz = r0
        rmax = r0
        is_sphere = True
    else:
        rx, ry, rz = _xyz(radii)
        rx = rx if rx > 1e-4 else 1e-4
        ry = ry if ry > 1e-4 else 1e-4
        rz = rz if rz > 1e-4 else 1e-4
        rmax = rx if rx >= ry else ry
        if rz > rmax:
            rmax = rz
        is_sphere = abs(rx - ry) < 1e-6 and abs(rx - rz) < 1e-6

    xc, yc, zcf = cam._pt_to_cam(cx0, cy0, cz0)
    fnear = cam._fnear
    if zcf + rmax <= fnear:
        return False

    W, H = fb.W, fb.H
    ff = cam._ff
    z_safe = zcf - rmax
    if z_safe < fnear * 0.5:
        z_safe = fnear * 0.5
    rp = rmax * ff / z_safe + 1.5
    z_div = zcf if zcf > fnear else fnear
    sx = cam._fcx + ff * xc / z_div
    sy = cam._fcy - ff * yc / z_div
    x0 = math.floor(sx - rp)
    x1 = math.ceil(sx + rp)
    y0 = math.floor(sy - rp)
    y1 = math.ceil(sy + rp)
    if x0 < 0:
        x0 = 0
    if x1 >= W:
        x1 = W - 1
    if y0 < 0:
        y0 = 0
    if y1 >= H:
        y1 = H - 1
    if x1 < x0 or y1 < y0:
        return False

    cpx, cpy, cpz = cam._px, cam._py, cam._pz
    ox = cpx - cx0
    oy = cpy - cy0
    oz = cpz - cz0
    z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]

    if is_sphere and surface_fn is None:
        # Fast exact sphere path: reuses cached cam._dd and needs zero rot/sqrt for normals!
        ux, uy, uz, dd_full = cam._unnorm_rays_and_dd()
        dx = ux[y0 : y1 + 1, x0 : x1 + 1]
        dy = uy[y0 : y1 + 1, x0 : x1 + 1]
        dz = uz[y0 : y1 + 1, x0 : x1 + 1]
        a = dd_full[y0 : y1 + 1, x0 : x1 + 1]
        b = F32(ox) * dx + F32(oy) * dy + F32(oz) * dz
        c_val = F32(ox * ox + oy * oy + oz * oz - rx * rx)
        disc = b * b - a * c_val
        hy, hx = np.nonzero(disc >= _F32_ZERO)
        if len(hy) == 0:
            return False
        tv = (-b[hy, hx] - np.sqrt(disc[hy, hx])) / np.maximum(a[hy, hx], _F32_EPS)
        vis = (tv > F32(fnear)) & (tv < z_sub[hy, hx])
        if not vis.any():
            return False
        if not vis.all():
            vi = vis.nonzero()[0]
            hy, hx, tv = hy[vi], hx[vi], tv[vi]
        px = F32(cpx) + tv * dx[hy, hx]
        py = F32(cpy) + tv * dy[hy, hx]
        pz = F32(cpz) + tv * dz[hy, hx]
        inv_r = F32(1.0 / rx)
        nwx = (px - F32(cx0)) * inv_r
        nwy = (py - F32(cy0)) * inv_r
        nwz = (pz - F32(cz0)) * inv_r
        albedo_in = _xyz(color)
        em_extra = None
    else:
        ux, uy, uz = cam.unnorm_rays()
        dx = ux[y0 : y1 + 1, x0 : x1 + 1]
        dy = uy[y0 : y1 + 1, x0 : x1 + 1]
        dz = uz[y0 : y1 + 1, x0 : x1 + 1]
        irx = 1.0 / rx
        iry = 1.0 / ry
        irz = 1.0 / rz

        if rot is None:
            sox, soy, soz = ox * irx, oy * iry, oz * irz
            sdx = dx * F32(irx)
            sdy = dy * F32(iry)
            sdz = dz * F32(irz)
        else:
            R = rot if (type(rot) is np.ndarray and rot.dtype == F32) else np.asarray(rot, F32)
            r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
            r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
            r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
            # Fuse R.T and (irx, iry, irz) into 9 scalars -> saves 3 full 2D array muls!
            sox = (ox * r00 + oy * r10 + oz * r20) * irx
            soy = (ox * r01 + oy * r11 + oz * r21) * iry
            soz = (ox * r02 + oy * r12 + oz * r22) * irz
            sdx = dx * F32(r00 * irx) + dy * F32(r10 * irx) + dz * F32(r20 * irx)
            sdy = dx * F32(r01 * iry) + dy * F32(r11 * iry) + dz * F32(r21 * iry)
            sdz = dx * F32(r02 * irz) + dy * F32(r12 * irz) + dz * F32(r22 * irz)

        a = sdx * sdx + sdy * sdy + sdz * sdz
        b = F32(sox) * sdx + F32(soy) * sdy + F32(soz) * sdz
        c_val = F32(sox * sox + soy * soy + soz * soz - 1.0)
        disc = b * b - a * c_val
        hy, hx = np.nonzero(disc >= _F32_ZERO)
        if len(hy) == 0:
            return False

        tv = (-b[hy, hx] - np.sqrt(disc[hy, hx])) / np.maximum(a[hy, hx], _F32_EPS)
        vis = (tv > F32(fnear)) & (tv < z_sub[hy, hx])
        if not vis.any():
            return False
        if not vis.all():
            vi = vis.nonzero()[0]
            hy, hx, tv = hy[vi], hx[vi], tv[vi]

        lx = F32(sox) + tv * sdx[hy, hx]
        ly = F32(soy) + tv * sdy[hy, hx]
        lz = F32(soz) + tv * sdz[hy, hx]
        if is_sphere:
            nlx, nly, nlz = lx, ly, lz
        else:
            nlx = lx * F32(irx)
            nly = ly * F32(iry)
            nlz = lz * F32(irz)
            inv_nl = _F32_ONE / np.sqrt(np.maximum(nlx * nlx + nly * nly + nlz * nlz, F32(1e-12)))
            nlx = nlx * inv_nl
            nly = nly * inv_nl
            nlz = nlz * inv_nl

        if rot is None:
            nwx, nwy, nwz = nlx, nly, nlz
        else:
            nwx = nlx * F32(r00) + nly * F32(r01) + nlz * F32(r02)
            nwy = nlx * F32(r10) + nly * F32(r11) + nlz * F32(r12)
            nwz = nlx * F32(r20) + nly * F32(r21) + nlz * F32(r22)

        px = F32(cpx) + tv * dx[hy, hx]
        py = F32(cpy) + tv * dy[hy, hx]
        pz = F32(cpz) + tv * dz[hy, hx]

        em_extra = None
        if surface_fn is not None:
            base_col = np.broadcast_to(v3(color).reshape(1, 3), (len(tv), 3)).copy()
            res = surface_fn(lx, ly, lz, base_col)
            if isinstance(res, tuple):
                albedo_in, em_extra = res
            elif res is not None:
                albedo_in = res
            else:
                albedo_in = base_col
        else:
            albedo_in = _xyz(color)

    em_scalar = 0.0
    em_arr = em_extra
    if isinstance(emissive, (int, float, np.floating)):
        em_scalar = float(emissive)
    elif np.ndim(emissive) == 0:
        em_scalar = float(emissive)
    else:
        ev = _xyz(emissive)
        if em_arr is None:
            em_arr = ev
        else:
            em_arr = em_arr + np.array(ev, F32)

    ldx, ldy, ldz = _norm_xyz(light_dir)
    lcr, lcg, lcb = _DEF_LCOL_TUP if light_col is _DEF_LCOL_TUP else _xyz(light_col)
    asr, asg, asb = _DEF_ASKY_TUP if amb_sky is _DEF_ASKY_TUP else _xyz(amb_sky)
    agr, agg, agb = _DEF_AGND_TUP if amb_gnd is _DEF_AGND_TUP else _xyz(amb_gnd)
    clights = _cull_lights_sphere(_compile_point_lights(point_lights), cx0, cy0, cz0, rmax)

    rim_rgb = None
    if rim_strength > 0.0:
        if rim_color is not None:
            rim_rgb = _xyz(rim_color)
        else:
            rim_rgb = (asr * 2.2, asg * 2.2, asb * 2.2)

    lit = _shade_xyz(
        px, py, pz,
        nwx, nwy, nwz,
        albedo_in,
        cpx, cpy, cpz,
        ldx, ldy, ldz,
        lcr, lcg, lcb,
        asr, asg, asb,
        agr, agg, agb,
        clights,
        spec, spec_power,
        em_arr,
        em_scalar=em_scalar,
        rim_strength=rim_strength,
        rim_rgb=rim_rgb,
    )

    rgb_sub = fb.rgb[y0 : y1 + 1, x0 : x1 + 1]
    mat_sub = fb.matbuf[y0 : y1 + 1, x0 : x1 + 1]
    alf = max(0.0, min(1.0, float(alpha)))
    if alf >= 0.999:
        rgb_sub[hy, hx] = lit
        z_sub[hy, hx] = tv
        mat_sub[hy, hx] = U8(mat_id)
    else:
        al = F32(alf)
        rgb_sub[hy, hx] = rgb_sub[hy, hx] * (_F32_ONE - al) + lit * al
        if alf >= 0.5:
            z_sub[hy, hx] = tv
            mat_sub[hy, hx] = U8(mat_id)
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
    """Analytic 3D (optionally tapered) capsule with exact perspective Z & normals."""
    ax, ay, az = _xyz(p0)
    bx, by, bz = _xyz(p1)
    r0 = float(radius)
    if r0 < 1e-4:
        r0 = 1e-4
    rb = r0 if r1 is None else (float(r1) if float(r1) > 1e-4 else 1e-4)
    bax, bay, baz = bx - ax, by - ay, bz - az
    baba = bax * bax + bay * bay + baz * baz
    if baba < 1e-7:
        return draw_ellipsoid_3d(
            fb, cam, p0, r0 if r0 >= rb else rb, color, mat_id=mat_id,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec=spec, spec_power=spec_power, emissive=emissive, alpha=alpha,
        )

    axc, ayc, azf = cam._pt_to_cam(ax, ay, az)
    bxc, byc, bzf = cam._pt_to_cam(bx, by, bz)
    rmax = r0 if r0 >= rb else rb
    fnear = cam._fnear
    if (azf if azf >= bzf else bzf) + rmax <= fnear:
        return False

    W, H = fb.W, fb.H
    ff = cam._ff
    # Anti-aliasing min screen radius so thin tubes fade instead of vanishing/shimmering
    zmid = 0.5 * (azf + bzf)
    if zmid < fnear:
        zmid = fnear
    r_min_w = 0.48 * zmid / (ff if ff > 1.0 else 1.0)
    r0_eff = r0 if r0 >= r_min_w else r_min_w
    rb_eff = rb if rb >= r_min_w else r_min_w
    rmax_eff = r0_eff if r0_eff >= rb_eff else rb_eff
    thin_fade = rmax / rmax_eff
    if thin_fade > 1.0:
        thin_fade = 1.0

    min_z = azf if azf <= bzf else bzf
    if min_z - rmax_eff < fnear:
        x0, x1, y0, y1 = 0, W - 1, 0, H - 1
    else:
        fcx, fcy = cam._fcx, cam._fcy
        za_s = azf if azf > fnear else fnear
        zb_s = bzf if bzf > fnear else fnear
        sxa = fcx + ff * axc / za_s
        sya = fcy - ff * ayc / za_s
        sxb = fcx + ff * bxc / zb_s
        syb = fcy - ff * byc / zb_s
        ha = azf - r0_eff
        hb = bzf - rb_eff
        nf2 = fnear * 0.5
        rpa = r0_eff * ff / (ha if ha > nf2 else nf2) + 1.5
        rpb = rb_eff * ff / (hb if hb > nf2 else nf2) + 1.5
        x0 = math.floor(min(sxa - rpa, sxb - rpb))
        x1 = math.ceil(max(sxa + rpa, sxb + rpb))
        y0 = math.floor(min(sya - rpa, syb - rpb))
        y1 = math.ceil(max(sya + rpa, syb + rpb))
        if x0 < 0:
            x0 = 0
        if x1 >= W:
            x1 = W - 1
        if y0 < 0:
            y0 = 0
        if y1 >= H:
            y1 = H - 1
        if x1 < x0 or y1 < y0:
            return False

    ux, uy, uz, dd_full = cam._unnorm_rays_and_dd()
    dx = ux[y0 : y1 + 1, x0 : x1 + 1]
    dy = uy[y0 : y1 + 1, x0 : x1 + 1]
    dz = uz[y0 : y1 + 1, x0 : x1 + 1]
    dd = dd_full[y0 : y1 + 1, x0 : x1 + 1]

    cpx, cpy, cpz = cam._px, cam._py, cam._pz
    oax, oay, oaz = cpx - ax, cpy - ay, cpz - az
    oaoa = oax * oax + oay * oay + oaz * oaz
    baoa = bax * oax + bay * oay + baz * oaz
    baba_f = F32(baba)
    baoa_f = F32(baoa)

    bard = F32(bax) * dx + F32(bay) * dy + F32(baz) * dz
    da = F32(oax) * dx + F32(oay) * dy + F32(oaz) * dz

    # Exact bounding cylinder test using rmax_eff rejects all empty AABB pixels in 6 ops!
    k2 = baba_f * dd - bard * bard
    k1 = baba_f * da - baoa_f * bard
    k0_max = F32(baba * (oaoa - rmax_eff * rmax_eff) - baoa * baoa)
    h_disc_max = k1 * k1 - k2 * k0_max

    cy, cx = np.nonzero(h_disc_max >= _F32_ZERO)
    if len(cy) == 0:
        return False

    # All remaining math runs ONLY on the small 1D set of candidate pixels!
    k2c = k2[cy, cx]
    k1c = k1[cy, cx]
    bardc = bard[cy, cx]
    dac = da[cy, cx]
    ddc = dd[cy, cx]
    tapered = abs(rb_eff - r0_eff) > 1e-6

    if tapered:
        h_est = (baoa_f * ddc - dac * bardc) / np.maximum(k2c, _F32_EPS)
        h_est.clip(_F32_ZERO, _F32_ONE, out=h_est)
        rr = F32(r0_eff) + F32(rb_eff - r0_eff) * h_est
        k0c = baba_f * (F32(oaoa) - rr * rr) - F32(baoa * baoa)
        hdc = k1c * k1c - k2c * k0c
        hd_ok = hdc >= _F32_ZERO
        tb = (-k1c - np.sqrt(np.maximum(hdc, _F32_ZERO))) / np.maximum(k2c, _F32_EPS)
        yb = baoa_f + tb * bardc
        body = hd_ok & (yb >= _F32_ZERO) & (yb <= baba_f)
    else:
        hdc = h_disc_max[cy, cx]
        tb = (-k1c - np.sqrt(hdc)) / np.maximum(k2c, _F32_EPS)
        yb = baoa_f + tb * bardc
        body = (yb >= _F32_ZERO) & (yb <= baba_f)

    t = tb
    hpar = yb * F32(1.0 / baba)
    if not body.all():
        ei = (~body).nonzero()[0]
        end_sel = (yb[ei] > F32(0.5 * baba)).astype(F32)
        if tapered:
            r_end = np.where(end_sel > _F32_HALF, F32(rb_eff), F32(r0_eff))
            r_end2 = r_end * r_end
        else:
            r_end2 = F32(r0_eff * r0_eff)
        b2 = dac[ei] - end_sel * bardc[ei]
        c2 = F32(oaoa) - r_end2 + end_sel * F32(baba - 2.0 * baoa)
        dd_e = ddc[ei]
        h2 = b2 * b2 - dd_e * c2
        cap_ok = h2 >= _F32_ZERO
        tc = np.full(len(ei), F32(1e9), F32)
        if cap_ok.any():
            ck = cap_ok.nonzero()[0]
            tc[ck] = (-b2[ck] - np.sqrt(h2[ck])) / np.maximum(dd_e[ck], _F32_EPS)
        t[ei] = tc
        hpar[ei] = end_sel

    z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]
    vis = (t > F32(fnear)) & (t < z_sub[cy, cx]) & (t < F32(1e8))
    if not vis.any():
        return False
    if not vis.all():
        vi = vis.nonzero()[0]
        vy, vx, tv, hv = cy[vi], cx[vi], t[vi], hpar[vi]
    else:
        vy, vx, tv, hv = cy, cx, t, hpar
    hv.clip(_F32_ZERO, _F32_ONE, out=hv)

    px = F32(cpx) + tv * dx[vy, vx]
    py = F32(cpy) + tv * dy[vy, vx]
    pz = F32(cpz) + tv * dz[vy, vx]

    nx = px - (F32(ax) + hv * F32(bax))
    ny = py - (F32(ay) + hv * F32(bay))
    nz = pz - (F32(az) + hv * F32(baz))
    inv_n = _F32_ONE / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, _F32_EPS14))
    nx *= inv_n
    ny *= inv_n
    nz *= inv_n

    car, cag, cab = _xyz(color)
    em_extra = None
    if surface_fn is not None:
        if color_b is not None:
            cbr, cbg, cbb = _xyz(color_b)
            albedo_in = np.empty((len(tv), 3), F32)
            albedo_in[:, 0] = F32(car) + F32(cbr - car) * hv
            albedo_in[:, 1] = F32(cag) + F32(cbg - cag) * hv
            albedo_in[:, 2] = F32(cab) + F32(cbb - cab) * hv
        else:
            albedo_in = np.empty((len(tv), 3), F32)
            albedo_in[:, 0] = F32(car)
            albedo_in[:, 1] = F32(cag)
            albedo_in[:, 2] = F32(cab)
        nrm = np.empty((len(tv), 3), F32)
        nrm[:, 0] = nx
        nrm[:, 1] = ny
        nrm[:, 2] = nz
        res = surface_fn(hv, nrm, albedo_in)
        if isinstance(res, tuple):
            albedo_in, em_extra = res
        elif res is not None:
            albedo_in = res
    elif color_b is not None:
        cbr, cbg, cbb = _xyz(color_b)
        albedo_in = np.empty((len(tv), 3), F32)
        albedo_in[:, 0] = F32(car) + F32(cbr - car) * hv
        albedo_in[:, 1] = F32(cag) + F32(cbg - cag) * hv
        albedo_in[:, 2] = F32(cab) + F32(cbb - cab) * hv
    else:
        albedo_in = (car, cag, cab)

    em_scalar = 0.0
    em_arr = em_extra
    if isinstance(emissive, (int, float, np.floating)):
        em_scalar = float(emissive)
    elif np.ndim(emissive) == 0:
        em_scalar = float(emissive)
    else:
        ev = _xyz(emissive)
        if em_arr is None:
            em_arr = ev
        else:
            em_arr = em_arr + np.array(ev, F32)

    ldx, ldy, ldz = _norm_xyz(light_dir)
    lcr, lcg, lcb = _DEF_LCOL_TUP if light_col is _DEF_LCOL_TUP else _xyz(light_col)
    asr, asg, asb = _DEF_ASKY_TUP if amb_sky is _DEF_ASKY_TUP else _xyz(amb_sky)
    agr, agg, agb = _DEF_AGND_TUP if amb_gnd is _DEF_AGND_TUP else _xyz(amb_gnd)
    clights = _cull_lights_sphere(
        _compile_point_lights(point_lights),
        0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz),
        0.5 * math.sqrt(baba) + rmax_eff,
    )

    lit = _shade_xyz(
        px, py, pz,
        nx, ny, nz,
        albedo_in,
        cpx, cpy, cpz,
        ldx, ldy, ldz,
        lcr, lcg, lcb,
        asr, asg, asb,
        agr, agg, agb,
        clights,
        spec, spec_power,
        em_arr,
        em_scalar=em_scalar,
    )

    rgb_sub = fb.rgb[y0 : y1 + 1, x0 : x1 + 1]
    mat_sub = fb.matbuf[y0 : y1 + 1, x0 : x1 + 1]
    alf = max(0.0, min(1.0, float(alpha) * thin_fade))
    if alf >= 0.999:
        rgb_sub[vy, vx] = lit
        z_sub[vy, vx] = tv
        mat_sub[vy, vx] = U8(mat_id)
    else:
        al = F32(alf)
        rgb_sub[vy, vx] = rgb_sub[vy, vx] * (_F32_ONE - al) + lit * al
        if alf >= 0.5:
            z_sub[vy, vx] = tv
            mat_sub[vy, vx] = U8(mat_id)
    return True


def draw_capsules_batch(
    fb: FrameBuffer3D,
    cam: Camera3D,
    caps,
    light_dir=(0.45, 0.78, 0.43),
    light_col=(1.0, 0.96, 0.90),
    amb_sky=(0.28, 0.32, 0.42),
    amb_gnd=(0.14, 0.12, 0.16),
    point_lights=(),
) -> int:
    """Batch-render opaque analytic 3D capsules in a single vectorized pass (~9x faster).

    Each element of `caps` is a tuple:
      `(ax, ay, az, bx, by, bz, r0, r1, c0r, c0g, c0b, c1r, c1g, c1b, mat_id, spec, spec_power, em_scalar)`
    """
    if not caps:
        return 0
    W, H = fb.W, fb.H
    ff, fcx, fcy, fnear = cam._ff, cam._fcx, cam._fcy, cam._fnear
    cpx, cpy, cpz = cam._px, cam._py, cam._pz
    rx_c, ry_c, rz_c = cam._rx, cam._ry, cam._rz
    ux_c, uy_c, uz_c = cam._ux, cam._uy, cam._uz
    fx_c, fy_c, fz_c = cam._fx, cam._fy, cam._fz
    nf2 = fnear * 0.5
    ff_safe = ff if ff > 1.0 else 1.0
    clights = _compile_point_lights(point_lights)

    kept_opaque = []
    kept_thin = []
    for item in caps:
        ax, ay, az, bx, by, bz, r0, rb, c0r, c0g, c0b, c1r, c1g, c1b, mid, sp, spw, em = item
        bax, bay, baz = bx - ax, by - ay, bz - az
        baba = bax * bax + bay * bay + baz * baz
        if baba < 1e-7:
            continue
        if r0 < 1e-4:
            r0 = 1e-4
        if rb < 1e-4:
            rb = 1e-4
        rmax = r0 if r0 >= rb else rb

        dax, day, daz = ax - cpx, ay - cpy, az - cpz
        azf = dax * fx_c + day * fy_c + daz * fz_c
        dbx, dby, dbz = bx - cpx, by - cpy, bz - cpz
        bzf = dbx * fx_c + dby * fy_c + dbz * fz_c
        if (azf if azf >= bzf else bzf) + rmax <= fnear:
            continue

        zmid = 0.5 * (azf + bzf)
        if zmid < fnear:
            zmid = fnear
        r_min_w = 0.48 * zmid / ff_safe
        r0_eff = r0 if r0 >= r_min_w else r_min_w
        rb_eff = rb if rb >= r_min_w else r_min_w
        rmax_eff = r0_eff if r0_eff >= rb_eff else rb_eff
        thin_fade = rmax / rmax_eff
        if thin_fade > 1.0:
            thin_fade = 1.0

        min_z = azf if azf <= bzf else bzf
        if min_z - rmax_eff < fnear:
            x0, x1, y0, y1 = 0, W - 1, 0, H - 1
        else:
            axc = dax * rx_c + day * ry_c + daz * rz_c
            ayc = dax * ux_c + day * uy_c + daz * uz_c
            bxc = dbx * rx_c + dby * ry_c + dbz * rz_c
            byc = dbx * ux_c + dby * uy_c + dbz * uz_c
            za_s = azf if azf > fnear else fnear
            zb_s = bzf if bzf > fnear else fnear
            sxa = fcx + ff * axc / za_s
            sya = fcy - ff * ayc / za_s
            sxb = fcx + ff * bxc / zb_s
            syb = fcy - ff * byc / zb_s
            ha = azf - r0_eff
            hb = bzf - rb_eff
            rpa = r0_eff * ff / (ha if ha > nf2 else nf2) + 1.5
            rpb = rb_eff * ff / (hb if hb > nf2 else nf2) + 1.5
            x0 = math.floor(min(sxa - rpa, sxb - rpb))
            x1 = math.ceil(max(sxa + rpa, sxb + rpb))
            y0 = math.floor(min(sya - rpa, syb - rpb))
            y1 = math.ceil(max(sya + rpa, syb + rpb))
            if x0 < 0:
                x0 = 0
            if x1 >= W:
                x1 = W - 1
            if y0 < 0:
                y0 = 0
            if y1 >= H:
                y1 = H - 1
            if x1 < x0 or y1 < y0:
                continue

        oax, oay, oaz = -dax, -day, -daz
        oaoa = oax * oax + oay * oay + oaz * oaz
        baoa = bax * oax + bay * oay + baz * oaz
        k0_max = baba * (oaoa - rmax_eff * rmax_eff) - baoa * baoa
        rec = (
            x0, x1 - x0 + 1, y0, y1 - y0 + 1,
            ax, ay, az, bax, bay, baz, baba,
            oax, oay, oaz, oaoa, baoa, r0_eff, rb_eff, k0_max,
            c0r, c0g, c0b, c1r, c1g, c1b, mid, sp, spw, em, thin_fade,
        )
        if thin_fade >= 0.999:
            kept_opaque.append(rec)
        else:
            kept_thin.append(rec)

    if not kept_opaque and not kept_thin:
        return 0

    ux, uy, uz, dd_full = cam._unnorm_rays_and_dd()
    ux_f = ux.ravel()
    uy_f = uy.ravel()
    uz_f = uz.ravel()
    dd_f = dd_full.ravel()
    zflat = fb.zbuf.reshape(-1)
    rgb_flat = fb.rgb.reshape(-1, 3)
    mat_flat = fb.matbuf.reshape(-1)
    ldx, ldy, ldz = _norm_xyz(light_dir)
    lcr, lcg, lcb = _DEF_LCOL_TUP if light_col is _DEF_LCOL_TUP else _xyz(light_col)
    asr, asg, asb = _DEF_ASKY_TUP if amb_sky is _DEF_ASKY_TUP else _xyz(amb_sky)
    agr, agg, agb = _DEF_AGND_TUP if amb_gnd is _DEF_AGND_TUP else _xyz(amb_gnd)
    HW = H * W

    written = 0
    for kept, is_thin in ((kept_opaque, False), (kept_thin, True)):
        nc = len(kept)
        if nc == 0:
            continue
        bx0 = np.array([k[0] for k in kept], I32)
        nw = np.array([k[1] for k in kept], I32)
        by0 = np.array([k[2] for k in kept], I32)
        nh = np.array([k[3] for k in kept], I32)

        row_tot = int(nh.sum())
        r_cid = np.repeat(np.arange(nc, dtype=I32), nh)
        r_off = np.arange(row_tot, dtype=I32) - np.repeat(np.cumsum(nh, dtype=I32) - nh, nh)
        r_y = r_off + np.repeat(by0, nh)
        r_nw = nw[r_cid]
        pix_tot = int(r_nw.sum())
        if pix_tot == 0:
            continue
        p_rid = np.repeat(np.arange(row_tot, dtype=I32), r_nw)
        p_off = np.arange(pix_tot, dtype=I32) - np.repeat(np.cumsum(r_nw, dtype=I32) - r_nw, r_nw)
        cid = r_cid[p_rid]
        px_i = p_off + bx0[cid]
        py_i = r_y[p_rid]
        lin = py_i * W + px_i

        dx = ux_f[lin]
        dy = uy_f[lin]
        dz = uz_f[lin]
        dd = dd_f[lin]

        arr = np.array([k[4:] for k in kept], F32)
        bax_v = arr[cid, 3]
        bay_v = arr[cid, 4]
        baz_v = arr[cid, 5]
        baba_v = arr[cid, 6]
        oax_v = arr[cid, 7]
        oay_v = arr[cid, 8]
        oaz_v = arr[cid, 9]
        baoa_v = arr[cid, 11]

        bard = bax_v * dx + bay_v * dy + baz_v * dz
        da = oax_v * dx + oay_v * dy + oaz_v * dz
        k2 = baba_v * dd - bard * bard
        k1 = baba_v * da - baoa_v * bard
        h_disc_max = k1 * k1 - k2 * arr[cid, 14]

        hit_m = h_disc_max >= _F32_ZERO
        if not hit_m.any():
            continue
        ci = hit_m.nonzero()[0]
        cid = cid[ci]
        lin = lin[ci]
        dx = dx[ci]
        dy = dy[ci]
        dz = dz[ci]
        dd = dd[ci]
        k2 = k2[ci]
        k1 = k1[ci]
        bard = bard[ci]
        da = da[ci]
        baba_v = baba_v[ci]
        baoa_v = baoa_v[ci]
        oaoa_v = arr[cid, 10]
        r0_v = arr[cid, 12]
        rb_v = arr[cid, 13]

        h_est = (baoa_v * dd - da * bard) / np.maximum(k2, _F32_EPS)
        h_est.clip(_F32_ZERO, _F32_ONE, out=h_est)
        rr = r0_v + (rb_v - r0_v) * h_est
        k0 = baba_v * (oaoa_v - rr * rr) - baoa_v * baoa_v
        hdc = k1 * k1 - k2 * k0
        hd_ok = hdc >= _F32_ZERO
        tb = (-k1 - np.sqrt(np.maximum(hdc, _F32_ZERO))) / np.maximum(k2, _F32_EPS)
        yb = baoa_v + tb * bard
        body = hd_ok & (yb >= _F32_ZERO) & (yb <= baba_v)

        t = tb
        hpar = yb / baba_v
        if not body.all():
            ei = (~body).nonzero()[0]
            end_sel = (yb[ei] > _F32_HALF * baba_v[ei]).astype(F32)
            r_end = np.where(end_sel > _F32_HALF, rb_v[ei], r0_v[ei])
            b2 = da[ei] - end_sel * bard[ei]
            c2 = oaoa_v[ei] - r_end * r_end + end_sel * (baba_v[ei] - F32(2.0) * baoa_v[ei])
            dd_e = dd[ei]
            h2 = b2 * b2 - dd_e * c2
            cap_ok = h2 >= _F32_ZERO
            tc = np.full(len(ei), F32(1e9), F32)
            if cap_ok.any():
                ck = cap_ok.nonzero()[0]
                tc[ck] = (-b2[ck] - np.sqrt(h2[ck])) / np.maximum(dd_e[ck], _F32_EPS)
            t[ei] = tc
            hpar[ei] = end_sel

        vis = (t > F32(fnear)) & (t < zflat[lin]) & (t < F32(1e8))
        if not vis.any():
            continue
        if not vis.all():
            vi = vis.nonzero()[0]
            lin, t, cid, hv = lin[vi], t[vi], cid[vi], hpar[vi]
            dx, dy, dz = dx[vi], dy[vi], dz[vi]
        else:
            hv = hpar

        n_h = len(lin)
        if nc > 1 and n_h > 1:
            if fb._win64 is None or fb._win64.size != HW:
                fb._win64 = np.full(HW, _EMPTY64, np.uint64)
            win64 = fb._win64
            key = (t.view(np.uint32).astype(np.uint64) << np.uint64(24)) | np.arange(n_h, dtype=np.uint64)
            np.minimum.at(win64, lin, key)
            wm = win64[lin] == key
            win64[lin] = _EMPTY64
            if not wm.all():
                wi = wm.nonzero()[0]
                lin, t, cid, hv = lin[wi], t[wi], cid[wi], hv[wi]
                dx, dy, dz = dx[wi], dy[wi], dz[wi]

        hv.clip(_F32_ZERO, _F32_ONE, out=hv)
        px = F32(cpx) + t * dx
        py = F32(cpy) + t * dy
        pz = F32(cpz) + t * dz
        nx = px - (arr[cid, 0] + hv * arr[cid, 3])
        ny = py - (arr[cid, 1] + hv * arr[cid, 4])
        nz = pz - (arr[cid, 2] + hv * arr[cid, 5])
        inv_n = _F32_ONE / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, _F32_EPS14))
        nx *= inv_n
        ny *= inv_n
        nz *= inv_n

        albedo = arr[cid, 15:18] + (arr[cid, 18:21] - arr[cid, 15:18]) * hv[:, None]
        em_s = arr[cid, 24]
        sp_v = arr[cid, 22]
        spw_v = arr[cid, 23]

        hemi = _F32_HALF * (ny + _F32_ONE)
        ndl = np.maximum(nx * F32(ldx) + ny * F32(ldy) + nz * F32(ldz), _F32_ZERO)
        irr_r = F32(agr) + F32(asr - agr) * hemi + F32(lcr) * ndl + em_s
        irr_g = F32(agg) + F32(asg - agg) * hemi + F32(lcg) * ndl + em_s
        irr_b = F32(agb) + F32(asb - agb) * hemi + F32(lcb) * ndl + em_s
        for lx, ly, lz, cr, cg, cb, inv_r2, inv_3r, _, _, _, _ in clights:
            dvx = lx - px
            dvy = ly - py
            dvz = lz - pz
            d2 = dvx * dvx + dvy * dvy + dvz * dvz
            d = np.sqrt(d2 + _F32_EPS6)
            ndp = np.maximum((nx * dvx + ny * dvy + nz * dvz) / d, _F32_ZERO)
            w = (F32(0.18) + F32(0.82) * ndp) * (
                (_F32_ONE / (_F32_ONE + d2 * inv_r2))
                * np.maximum(_F32_ONE - d * inv_3r, _F32_ZERO)
            )
            irr_r += cr * w
            irr_g += cg * w
            irr_b += cb * w

        lit_r = irr_r * albedo[:, 0]
        lit_g = irr_g * albedo[:, 1]
        lit_b = irr_b * albedo[:, 2]

        if (sp_v > _F32_ZERO).any():
            vdx = F32(cpx) - px
            vdy = F32(cpy) - py
            vdz = F32(cpz) - pz
            inv_vn = _F32_ONE / np.sqrt(np.maximum(vdx * vdx + vdy * vdy + vdz * vdz, F32(1e-12)))
            hx = vdx * inv_vn + F32(ldx)
            hy = vdy * inv_vn + F32(ldy)
            hz = vdz * inv_vn + F32(ldz)
            hn = np.sqrt(np.maximum(hx * hx + hy * hy + hz * hz, F32(1e-12)))
            ndh = np.maximum((nx * hx + ny * hy + nz * hz) / hn, _F32_ZERO)
            sp_term = (ndh ** spw_v) * sp_v
            sp_term *= (ndl > _F32_ZERO)
            lit_r += F32(lcr) * sp_term
            lit_g += F32(lcg) * sp_term
            lit_b += F32(lcb) * sp_term

        out = np.empty((len(lin), 3), F32)
        out[:, 0] = lit_r
        out[:, 1] = lit_g
        out[:, 2] = lit_b
        if not is_thin:
            rgb_flat[lin] = out
            zflat[lin] = t
            mat_flat[lin] = arr[cid, 21].astype(U8)
        else:
            al_v = arr[cid, 25]
            al1 = al_v[:, None]
            rgb_flat[lin] = rgb_flat[lin] * (_F32_ONE - al1) + out * al1
            solid = al_v >= _F32_HALF
            if solid.any():
                si = solid.nonzero()[0]
                slin = lin[si]
                zflat[slin] = t[si]
                mat_flat[slin] = arr[cid[si], 21].astype(U8)
        written += len(lin)
    return written


def draw_ellipsoids_batch(
    fb: FrameBuffer3D,
    cam: Camera3D,
    ells,
    light_dir=(0.45, 0.78, 0.43),
    light_col=(1.0, 0.96, 0.90),
    amb_sky=(0.28, 0.32, 0.42),
    amb_gnd=(0.14, 0.12, 0.16),
    point_lights=(),
) -> int:
    """Batch-render opaque non-textured analytic 3D ellipsoids in a single vectorized pass.

    Each element of `ells` is a tuple:
      `(cx, cy, cz, rx, ry, rz, rot_or_None, cr, cg, cb, mat_id, spec, spec_power, em_scalar, rcr, rcg, rcb, rim_str)`
    """
    if not ells:
        return 0
    W, H = fb.W, fb.H
    ff, fcx, fcy, fnear = cam._ff, cam._fcx, cam._fcy, cam._fnear
    cpx, cpy, cpz = cam._px, cam._py, cam._pz
    rx_c, ry_c, rz_c = cam._rx, cam._ry, cam._rz
    ux_c, uy_c, uz_c = cam._ux, cam._uy, cam._uz
    fx_c, fy_c, fz_c = cam._fx, cam._fy, cam._fz
    nf2 = fnear * 0.5
    clights = _compile_point_lights(point_lights)

    kept = []
    for item in ells:
        cx0, cy0, cz0, rx, ry, rz, rot, cr, cg, cb, mid, sp, spw, em, rcr, rcg, rcb, rstr = item
        if rx < 1e-4:
            rx = 1e-4
        if ry < 1e-4:
            ry = 1e-4
        if rz < 1e-4:
            rz = 1e-4
        rmax = rx if rx >= ry else ry
        if rz > rmax:
            rmax = rz

        dx0, dy0, dz0 = cx0 - cpx, cy0 - cpy, cz0 - cpz
        zcf = dx0 * fx_c + dy0 * fy_c + dz0 * fz_c
        if zcf + rmax <= fnear:
            continue
        xc = dx0 * rx_c + dy0 * ry_c + dz0 * rz_c
        yc = dx0 * ux_c + dy0 * uy_c + dz0 * uz_c
        z_safe = zcf - rmax
        if z_safe < nf2:
            z_safe = nf2
        rp = rmax * ff / z_safe + 1.5
        z_div = zcf if zcf > fnear else fnear
        sx = fcx + ff * xc / z_div
        sy = fcy - ff * yc / z_div
        x0 = math.floor(sx - rp)
        x1 = math.ceil(sx + rp)
        y0 = math.floor(sy - rp)
        y1 = math.ceil(sy + rp)
        if x0 < 0:
            x0 = 0
        if x1 >= W:
            x1 = W - 1
        if y0 < 0:
            y0 = 0
        if y1 >= H:
            y1 = H - 1
        if x1 < x0 or y1 < y0:
            continue

        ox, oy, oz = -dx0, -dy0, -dz0
        irx, iry, irz = 1.0 / rx, 1.0 / ry, 1.0 / rz
        if rot is None:
            r00 = r11 = r22 = 1.0
            r01 = r02 = r10 = r12 = r20 = r21 = 0.0
            sox, soy, soz = ox * irx, oy * iry, oz * irz
            m00, m10, m20 = irx, 0.0, 0.0
            m01, m11, m21 = 0.0, iry, 0.0
            m02, m12, m22 = 0.0, 0.0, irz
        else:
            r00, r01, r02 = float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])
            r10, r11, r12 = float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])
            r20, r21, r22 = float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])
            sox = (ox * r00 + oy * r10 + oz * r20) * irx
            soy = (ox * r01 + oy * r11 + oz * r21) * iry
            soz = (ox * r02 + oy * r12 + oz * r22) * irz
            m00, m10, m20 = r00 * irx, r10 * irx, r20 * irx
            m01, m11, m21 = r01 * iry, r11 * iry, r21 * iry
            m02, m12, m22 = r02 * irz, r12 * irz, r22 * irz
        c_val = sox * sox + soy * soy + soz * soz - 1.0
        kept.append((
            x0, x1 - x0 + 1, y0, y1 - y0 + 1,
            sox, soy, soz, c_val, irx, iry, irz,
            m00, m10, m20, m01, m11, m21, m02, m12, m22,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            cr, cg, cb, mid, sp, spw, em, rcr, rcg, rcb, rstr,
        ))

    ne = len(kept)
    if ne == 0:
        return 0
    bx0 = np.array([k[0] for k in kept], I32)
    nw = np.array([k[1] for k in kept], I32)
    by0 = np.array([k[2] for k in kept], I32)
    nh = np.array([k[3] for k in kept], I32)

    row_tot = int(nh.sum())
    r_eid = np.repeat(np.arange(ne, dtype=I32), nh)
    r_off = np.arange(row_tot, dtype=I32) - np.repeat(np.cumsum(nh, dtype=I32) - nh, nh)
    r_y = r_off + np.repeat(by0, nh)
    r_nw = nw[r_eid]
    pix_tot = int(r_nw.sum())
    if pix_tot == 0:
        return 0
    p_rid = np.repeat(np.arange(row_tot, dtype=I32), r_nw)
    p_off = np.arange(pix_tot, dtype=I32) - np.repeat(np.cumsum(r_nw, dtype=I32) - r_nw, r_nw)
    eid = r_eid[p_rid]
    px_i = p_off + bx0[eid]
    py_i = r_y[p_rid]
    lin = py_i * W + px_i

    ux, uy, uz = cam.unnorm_rays()
    dx = ux.ravel()[lin]
    dy = uy.ravel()[lin]
    dz = uz.ravel()[lin]

    arr = np.array([k[4:] for k in kept], F32)
    sdx = dx * arr[eid, 7] + dy * arr[eid, 8] + dz * arr[eid, 9]
    sdy = dx * arr[eid, 10] + dy * arr[eid, 11] + dz * arr[eid, 12]
    sdz = dx * arr[eid, 13] + dy * arr[eid, 14] + dz * arr[eid, 15]
    a = sdx * sdx + sdy * sdy + sdz * sdz
    b = arr[eid, 0] * sdx + arr[eid, 1] * sdy + arr[eid, 2] * sdz
    disc = b * b - a * arr[eid, 3]

    hit_m = disc >= _F32_ZERO
    if not hit_m.any():
        return 0
    hi = hit_m.nonzero()[0]
    eid, lin = eid[hi], lin[hi]
    dx, dy, dz = dx[hi], dy[hi], dz[hi]
    sdx, sdy, sdz = sdx[hi], sdy[hi], sdz[hi]
    t = (-b[hi] - np.sqrt(disc[hi])) / np.maximum(a[hi], _F32_EPS)

    zflat = fb.zbuf.reshape(-1)
    vis = (t > F32(fnear)) & (t < zflat[lin])
    if not vis.any():
        return 0
    if not vis.all():
        vi = vis.nonzero()[0]
        eid, lin, t = eid[vi], lin[vi], t[vi]
        dx, dy, dz = dx[vi], dy[vi], dz[vi]
        sdx, sdy, sdz = sdx[vi], sdy[vi], sdz[vi]

    n_h = len(lin)
    if ne > 1 and n_h > 1:
        HW = H * W
        if fb._win64 is None or fb._win64.size != HW:
            fb._win64 = np.full(HW, _EMPTY64, np.uint64)
        win64 = fb._win64
        key = (t.view(np.uint32).astype(np.uint64) << np.uint64(24)) | np.arange(n_h, dtype=np.uint64)
        np.minimum.at(win64, lin, key)
        wm = win64[lin] == key
        win64[lin] = _EMPTY64
        if not wm.all():
            wi = wm.nonzero()[0]
            eid, lin, t = eid[wi], lin[wi], t[wi]
            dx, dy, dz = dx[wi], dy[wi], dz[wi]
            sdx, sdy, sdz = sdx[wi], sdy[wi], sdz[wi]

    lx = arr[eid, 0] + t * sdx
    ly = arr[eid, 1] + t * sdy
    lz = arr[eid, 2] + t * sdz
    nlx = lx * arr[eid, 4]
    nly = ly * arr[eid, 5]
    nlz = lz * arr[eid, 6]
    inv_nl = _F32_ONE / np.sqrt(np.maximum(nlx * nlx + nly * nly + nlz * nlz, F32(1e-12)))
    nlx *= inv_nl
    nly *= inv_nl
    nlz *= inv_nl

    nx = nlx * arr[eid, 16] + nly * arr[eid, 17] + nlz * arr[eid, 18]
    ny = nlx * arr[eid, 19] + nly * arr[eid, 20] + nlz * arr[eid, 21]
    nz = nlx * arr[eid, 22] + nly * arr[eid, 23] + nlz * arr[eid, 24]

    px = F32(cpx) + t * dx
    py = F32(cpy) + t * dy
    pz = F32(cpz) + t * dz

    ldx, ldy, ldz = _norm_xyz(light_dir)
    lcr, lcg, lcb = _DEF_LCOL_TUP if light_col is _DEF_LCOL_TUP else _xyz(light_col)
    asr, asg, asb = _DEF_ASKY_TUP if amb_sky is _DEF_ASKY_TUP else _xyz(amb_sky)
    agr, agg, agb = _DEF_AGND_TUP if amb_gnd is _DEF_AGND_TUP else _xyz(amb_gnd)

    em_s = arr[eid, 31]
    hemi = _F32_HALF * (ny + _F32_ONE)
    ndl = np.maximum(nx * F32(ldx) + ny * F32(ldy) + nz * F32(ldz), _F32_ZERO)
    irr_r = F32(agr) + F32(asr - agr) * hemi + F32(lcr) * ndl + em_s
    irr_g = F32(agg) + F32(asg - agg) * hemi + F32(lcg) * ndl + em_s
    irr_b = F32(agb) + F32(asb - agb) * hemi + F32(lcb) * ndl + em_s
    for lpx, lpy, lpz, cr, cg, cb, inv_r2, inv_3r, _, _, _, _ in clights:
        dvx = lpx - px
        dvy = lpy - py
        dvz = lpz - pz
        d2 = dvx * dvx + dvy * dvy + dvz * dvz
        d = np.sqrt(d2 + _F32_EPS6)
        ndp = np.maximum((nx * dvx + ny * dvy + nz * dvz) / d, _F32_ZERO)
        w = (F32(0.18) + F32(0.82) * ndp) * (
            (_F32_ONE / (_F32_ONE + d2 * inv_r2))
            * np.maximum(_F32_ONE - d * inv_3r, _F32_ZERO)
        )
        irr_r += cr * w
        irr_g += cg * w
        irr_b += cb * w

    lit_r = irr_r * arr[eid, 25]
    lit_g = irr_g * arr[eid, 26]
    lit_b = irr_b * arr[eid, 27]

    sp_v = arr[eid, 29]
    rstr_v = arr[eid, 35]
    has_sp = bool((sp_v > _F32_ZERO).any())
    has_rim = bool((rstr_v > _F32_ZERO).any())
    if has_sp or has_rim:
        vdx = F32(cpx) - px
        vdy = F32(cpy) - py
        vdz = F32(cpz) - pz
        inv_vn = _F32_ONE / np.sqrt(np.maximum(vdx * vdx + vdy * vdy + vdz * vdz, F32(1e-12)))
        vdx *= inv_vn
        vdy *= inv_vn
        vdz *= inv_vn
        if has_sp:
            hx = vdx + F32(ldx)
            hy = vdy + F32(ldy)
            hz = vdz + F32(ldz)
            hn = np.sqrt(np.maximum(hx * hx + hy * hy + hz * hz, F32(1e-12)))
            ndh = np.maximum((nx * hx + ny * hy + nz * hz) / hn, _F32_ZERO)
            sp_term = (ndh ** arr[eid, 30]) * sp_v
            sp_term *= (ndl > _F32_ZERO)
            lit_r += F32(lcr) * sp_term
            lit_g += F32(lcg) * sp_term
            lit_b += F32(lcb) * sp_term
        if has_rim:
            ndv = nx * vdx + ny * vdy + nz * vdz
            ndv.clip(_F32_ZERO, _F32_ONE, out=ndv)
            rim = ((_F32_ONE - ndv) ** F32(2.2)) * rstr_v
            lit_r += arr[eid, 32] * rim
            lit_g += arr[eid, 33] * rim
            lit_b += arr[eid, 34] * rim

    out = np.empty((len(lin), 3), F32)
    out[:, 0] = lit_r
    out[:, 1] = lit_g
    out[:, 2] = lit_b
    fb.rgb.reshape(-1, 3)[lin] = out
    zflat[lin] = t
    fb.matbuf.reshape(-1)[lin] = arr[eid, 28].astype(U8)
    return len(lin)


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
    a = p0 if (type(p0) is np.ndarray and p0.dtype == F32) else np.asarray(p0, F32)
    b = p1 if (type(p1) is np.ndarray and p1.dtype == F32) else np.asarray(p1, F32)
    W, H = fb.W, fb.H
    hw = max(float(width_px) * 0.5, 0.35)
    glow_f = float(glow)
    pad = hw + (max(glow_f * 2.5, 1.5) if glow_f > 0.0 else 1.2)
    al = F32(max(0.0, min(1.0, float(alpha))))

    if a.ndim == 1 or len(a) <= 1:
        if a.ndim > 1:
            if len(a) == 0:
                return 0
            a = a[0]
            b = b[0]
            col_v = v3(color[0] if np.ndim(color) > 1 else color)
        else:
            col_v = v3(color)
        xa, ya, za = cam._pt_to_cam(float(a[0]), float(a[1]), float(a[2]))
        xb, yb, zb = cam._pt_to_cam(float(b[0]), float(b[1]), float(b[2]))
        nr = cam._fnear
        if za <= nr and zb <= nr:
            return 0
        if za < nr:
            t = (nr - za) / max(zb - za, 1e-6)
            xa, ya, za = xa + t * (xb - xa), ya + t * (yb - ya), nr
        elif zb < nr:
            t = (nr - zb) / max(za - zb, 1e-6)
            xb, yb, zb = xb + t * (xa - xb), yb + t * (ya - yb), nr

        f, cx, cy = cam._ff, cam._fcx, cam._fcy
        sxa, sya = cx + f * xa / za, cy - f * ya / za
        sxb, syb = cx + f * xb / zb, cy - f * yb / zb
        x0 = math.floor(min(sxa, sxb) - pad)
        x1 = math.ceil(max(sxa, sxb) + pad)
        y0 = math.floor(min(sya, syb) - pad)
        y1 = math.ceil(max(sya, syb) + pad)
        if x0 < 0:
            x0 = 0
        if x1 >= W:
            x1 = W - 1
        if y0 < 0:
            y0 = 0
        if y1 >= H:
            y1 = H - 1
        if x1 < x0 or y1 < y0:
            return 0

        xc_all, yc_all = cam._pixel_centers()
        xs = xc_all[:, x0 : x1 + 1]
        ys = yc_all[y0 : y1 + 1, :]
        dx, dy = F32(sxb - sxa), F32(syb - sya)
        inv_len2 = F32(1.0 / max(float(dx * dx + dy * dy), 1e-5))
        sxa_f, sya_f = F32(sxa), F32(sya)
        u = ((xs - sxa_f) * dx + (ys - sya_f) * dy) * inv_len2
        u.clip(_F32_ZERO, _F32_ONE, out=u)
        rx = xs - (sxa_f + u * dx)
        ry = ys - (sya_f + u * dy)
        dist2 = rx * rx + ry * ry
        vy, vx = np.nonzero(dist2 <= F32(pad * pad))
        if len(vy) == 0:
            return 0
        d2v = dist2[vy, vx]
        uv = u[vy, vx]
        dist = np.sqrt(d2v)
        core = (_F32_ONE - np.maximum(dist - F32(hw - 0.5), _F32_ZERO)).clip(_F32_ZERO, _F32_ONE)
        if glow_f > 0.0:
            halo = np.exp(-d2v * F32(1.0 / max((hw + glow_f * 1.4) ** 2, 0.5))) * F32(min(glow_f, 1.0))
            cov = np.maximum(core, halo)
        else:
            cov = core
        iza = F32(1.0 / za)
        izb = F32(1.0 / zb)
        z = _F32_ONE / np.maximum(iza + uv * (izb - iza), _F32_EPS6)
        z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]
        vis = (cov > F32(0.02)) & (z < z_sub[vy, vx] + F32(0.15))
        if not vis.any():
            return 0
        if not vis.all():
            vi = vis.nonzero()[0]
            vy, vx, cov, z = vy[vi], vx[vi], cov[vi], z[vi]
        w = cov * al
        rgb_sub = fb.rgb[y0 : y1 + 1, x0 : x1 + 1]
        mat_sub = fb.matbuf[y0 : y1 + 1, x0 : x1 + 1]
        if additive:
            rgb_sub[vy, vx] += col_v * w[:, None]
            bright = w > F32(0.25)
            if bright.any():
                mat_sub[vy[bright], vx[bright]] = U8(mat_id)
        else:
            w1 = w[:, None]
            rgb_sub[vy, vx] = rgb_sub[vy, vx] * (_F32_ONE - w1) + col_v * w1
            solid = w >= _F32_HALF
            if solid.any():
                svy, svx = vy[solid], vx[solid]
                z_sub[svy, svx] = z[solid]
                mat_sub[svy, svx] = U8(mat_id)
        return len(vy)

    # Vectorized strip-batched path for N >= 2 segments
    N = len(a)
    col_a = color if (type(color) is np.ndarray and color.dtype == F32) else np.asarray(color, F32)
    if col_a.ndim == 1:
        col_a = np.broadcast_to(col_a.reshape(1, 3), (N, 3))

    ac = cam._world_to_cam_arr(a)
    bc = cam._world_to_cam_arr(b)
    xa, ya, za = ac[:, 0], ac[:, 1], ac[:, 2]
    xb, yb, zb = bc[:, 0], bc[:, 1], bc[:, 2]
    nr = F32(cam._fnear)
    vis = (za > nr) | (zb > nr)
    if not vis.any():
        return 0
    if not vis.all():
        vi = vis.nonzero()[0]
        xa, ya, za = xa[vi], ya[vi], za[vi]
        xb, yb, zb = xb[vi], yb[vi], zb[vi]
        col_a = col_a[vi]
    else:
        xa, ya, za = xa.copy(), ya.copy(), za.copy()
        xb, yb, zb = xb.copy(), yb.copy(), zb.copy()

    ca = za < nr
    if ca.any():
        ci = ca.nonzero()[0]
        t = (nr - za[ci]) / np.maximum(zb[ci] - za[ci], _F32_EPS6)
        xa[ci] += t * (xb[ci] - xa[ci])
        ya[ci] += t * (yb[ci] - ya[ci])
        za[ci] = nr
    cb = zb < nr
    if cb.any():
        ci = cb.nonzero()[0]
        t = (nr - zb[ci]) / np.maximum(za[ci] - zb[ci], _F32_EPS6)
        xb[ci] += t * (xa[ci] - xb[ci])
        yb[ci] += t * (ya[ci] - yb[ci])
        zb[ci] = nr

    f, cx, cy = cam.f, cam.cx, cam.cy
    iza = _F32_ONE / za
    izb = _F32_ONE / zb
    sxa = cx + f * xa * iza
    sya = cy - f * ya * iza
    sxb = cx + f * xb * izb
    syb = cy - f * yb * izb

    pad_f = F32(pad)
    pad2 = F32(pad * pad)
    minx = np.minimum(sxa, sxb) - pad_f
    maxx = np.maximum(sxa, sxb) + pad_f
    miny = np.minimum(sya, syb) - pad_f
    maxy = np.maximum(sya, syb) + pad_f
    on_scr = (maxx >= _F32_ZERO) & (minx < F32(W)) & (maxy >= _F32_ZERO) & (miny < F32(H))
    if not on_scr.any():
        return 0
    if not on_scr.all():
        oi = on_scr.nonzero()[0]
        sxa, sya, sxb, syb = sxa[oi], sya[oi], sxb[oi], syb[oi]
        iza, izb = iza[oi], izb[oi]
        minx, maxx, miny, maxy = minx[oi], maxx[oi], miny[oi], maxy[oi]
        col_a = col_a[oi]

    dx_s = sxb - sxa
    dy_s = syb - sya
    inv_len2_s = _F32_ONE / np.maximum(dx_s * dx_s + dy_s * dy_s, F32(1e-5))
    R = int(math.ceil(pad * 1.415 + 0.5))
    offs = np.arange(-R, R + 1, dtype=I32)
    K = len(offs)

    horiz = np.abs(dx_s) >= np.abs(dy_s)
    cand_px = []
    cand_py = []
    cand_sid = []

    if horiz.any():
        hi = horiz.nonzero()[0]
        x0 = np.floor(minx[hi]).clip(0, W - 1).astype(I32)
        x1 = np.ceil(maxx[hi]).clip(0, W - 1).astype(I32)
        nx = np.maximum(x1 - x0 + 1, 0)
        tot = int(nx.sum())
        if tot > 0:
            s_idx = np.repeat(hi, nx)
            step = np.arange(tot, dtype=I32) - np.repeat(np.cumsum(nx, dtype=I32) - nx, nx)
            px = step + np.repeat(x0, nx)
            dx_h = dx_s[s_idx]
            safe_dx = np.where(np.abs(dx_h) > F32(1e-5), dx_h, _F32_ONE)
            t_x = ((px.astype(F32) + _F32_HALF - sxa[s_idx]) / safe_dx).clip(_F32_ZERO, _F32_ONE)
            ymid = np.rint(sya[s_idx] + t_x * dy_s[s_idx] - _F32_HALF).astype(I32)
            py2 = ymid[:, None] + offs[None, :]
            in_y = (py2 >= 0) & (py2 < H)
            if in_y.all():
                cand_px.append(np.repeat(px, K))
                cand_py.append(py2.ravel())
                cand_sid.append(np.repeat(s_idx, K))
            else:
                ri, ci_k = in_y.nonzero()
                cand_px.append(px[ri])
                cand_py.append(py2[ri, ci_k])
                cand_sid.append(s_idx[ri])

    if not horiz.all():
        vi = (~horiz).nonzero()[0]
        y0 = np.floor(miny[vi]).clip(0, H - 1).astype(I32)
        y1 = np.ceil(maxy[vi]).clip(0, H - 1).astype(I32)
        ny = np.maximum(y1 - y0 + 1, 0)
        tot = int(ny.sum())
        if tot > 0:
            s_idx = np.repeat(vi, ny)
            step = np.arange(tot, dtype=I32) - np.repeat(np.cumsum(ny, dtype=I32) - ny, ny)
            py = step + np.repeat(y0, ny)
            dy_v = dy_s[s_idx]
            safe_dy = np.where(np.abs(dy_v) > F32(1e-5), dy_v, _F32_ONE)
            t_y = ((py.astype(F32) + _F32_HALF - sya[s_idx]) / safe_dy).clip(_F32_ZERO, _F32_ONE)
            xmid = np.rint(sxa[s_idx] + t_y * dx_s[s_idx] - _F32_HALF).astype(I32)
            px2 = xmid[:, None] + offs[None, :]
            in_x = (px2 >= 0) & (px2 < W)
            if in_x.all():
                cand_px.append(px2.ravel())
                cand_py.append(np.repeat(py, K))
                cand_sid.append(np.repeat(s_idx, K))
            else:
                ri, ci_k = in_x.nonzero()
                cand_px.append(px2[ri, ci_k])
                cand_py.append(py[ri])
                cand_sid.append(s_idx[ri])

    if not cand_px:
        return 0
    if len(cand_px) == 1:
        px_i, py_i, sid = cand_px[0], cand_py[0], cand_sid[0]
    else:
        px_i = np.concatenate(cand_px)
        py_i = np.concatenate(cand_py)
        sid = np.concatenate(cand_sid)

    pxf = px_i.astype(F32) + _F32_HALF
    pyf = py_i.astype(F32) + _F32_HALF
    sx0 = sxa[sid]
    sy0 = sya[sid]
    dx = dx_s[sid]
    dy = dy_s[sid]
    u = ((pxf - sx0) * dx + (pyf - sy0) * dy) * inv_len2_s[sid]
    u.clip(_F32_ZERO, _F32_ONE, out=u)
    rx = pxf - (sx0 + u * dx)
    ry = pyf - (sy0 + u * dy)
    dist2 = rx * rx + ry * ry

    near_m = dist2 <= pad2
    if not near_m.any():
        return 0
    if not near_m.all():
        ni = near_m.nonzero()[0]
        px_i, py_i, sid, dist2, u = px_i[ni], py_i[ni], sid[ni], dist2[ni], u[ni]

    dist = np.sqrt(dist2)
    core = (_F32_ONE - np.maximum(dist - F32(hw - 0.5), _F32_ZERO)).clip(_F32_ZERO, _F32_ONE)
    if glow_f > 0.0:
        inv_hs2 = F32(1.0 / max((hw + glow_f * 1.4) ** 2, 0.5))
        halo = np.exp(-dist2 * inv_hs2) * F32(min(glow_f, 1.0))
        cov = np.maximum(core, halo)
    else:
        cov = core

    lin = py_i * W + px_i
    zflat = fb.zbuf.reshape(-1)
    iz = iza[sid] + u * (izb[sid] - iza[sid])
    z = _F32_ONE / np.maximum(iz, _F32_EPS6)
    vis_p = (cov > F32(0.02)) & (z < zflat[lin] + F32(0.15))
    if not vis_p.any():
        return 0
    if not vis_p.all():
        vi = vis_p.nonzero()[0]
        lin, sid, cov, z = lin[vi], sid[vi], cov[vi], z[vi]

    w = cov * al
    rgb_flat = fb.rgb.reshape(-1, 3)
    mat_flat = fb.matbuf.reshape(-1)
    c_add = col_a[sid] * w[:, None]

    if additive:
        _scatter_add_rgb(rgb_flat, lin, c_add, unique=(len(sxa) == 1))
        bright = w > F32(0.25)
        if bright.any():
            mat_flat[lin[bright]] = U8(mat_id)
    else:
        if len(sxa) > 1 and len(lin) > 1:
            HW = H * W
            if fb._win64 is None or fb._win64.size != HW:
                fb._win64 = np.full(HW, _EMPTY64, np.uint64)
            win64 = fb._win64
            key = (z.view(np.uint32).astype(np.uint64) << np.uint64(24)) | np.arange(len(lin), dtype=np.uint64)
            np.minimum.at(win64, lin, key)
            wm = win64[lin] == key
            win64[lin] = _EMPTY64
            if not wm.all():
                wi = wm.nonzero()[0]
                lin, w, z, c_add = lin[wi], w[wi], z[wi], c_add[wi]
        rgb_flat[lin] = rgb_flat[lin] * (_F32_ONE - w[:, None]) + c_add
        solid = w >= _F32_HALF
        if solid.any():
            si = solid.nonzero()[0]
            zflat[lin[si]] = z[si]
            mat_flat[lin[si]] = U8(mat_id)
    return len(lin)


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
    ox, oy, oz = _xyz(origin)
    tx, ty, tz = _xyz(target)
    xa, ya, za = cam._pt_to_cam(ox, oy, oz)
    xb, yb, zb = cam._pt_to_cam(tx, ty, tz)
    nr = cam._fnear
    if za <= nr and zb <= nr:
        return 0
    ra = float(r_start) if float(r_start) > 0.02 else 0.02
    rb = float(r_end) if float(r_end) > 0.02 else 0.02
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
    f, cx, cy = cam._ff, cam._fcx, cam._fcy
    sxa, sya = cx + f * xa / za, cy - f * ya / za
    sxb, syb = cx + f * xb / zb, cy - f * yb / zb
    max_wh = float(W if W >= H else H)
    rpa = min(ra * f / za, max_wh)
    rpb = min(rb * f / zb, max_wh)

    x0 = math.floor(min(sxa - rpa, sxb - rpb))
    x1 = math.ceil(max(sxa + rpa, sxb + rpb))
    y0 = math.floor(min(sya - rpa, syb - rpb))
    y1 = math.ceil(max(sya + rpa, syb + rpb))
    if x0 < 0:
        x0 = 0
    if x1 >= W:
        x1 = W - 1
    if y0 < 0:
        y0 = 0
    if y1 >= H:
        y1 = H - 1
    if x1 < x0 or y1 < y0:
        return 0

    nh_b = y1 - y0 + 1
    nw_b = x1 - x0 + 1
    dx_f = sxb - sxa
    dy_f = syb - sya
    len2_f = dx_f * dx_f + dy_f * dy_f
    inv_len2_f = 1.0 / max(len2_f, 1e-4)

    if nh_b * nw_b > 256 and len2_f > 1.0:
        # Exact 4-halfspace scanline span clipper for large/diagonal volumetric cones!
        L = math.sqrt(len2_f)
        ux_b, uy_b = dx_f / L, dy_f / L
        ax_u, ay_u = dx_f * inv_len2_f, dy_f * inv_len2_f
        c_u = -(sxa * ax_u + sya * ay_u)
        ax_p, ay_p = -uy_b, ux_b
        c_p = sxa * uy_b - sya * ux_b
        rpa_e = rpa if rpa >= 0.7 else 0.7
        rpb_e = rpb if rpb >= 0.7 else 0.7
        dr_e = rpb_e - rpa_e

        ys_i = np.arange(y0, y1 + 1, dtype=I32)
        ys_f = ys_i.astype(F32)
        lo = np.full(nh_b, F32(x0), F32)
        hi = np.full(nh_b, F32(x1), F32)
        # 4 half-spaces: u >= 0, 1 - u >= 0, r_lin + perp >= 0, r_lin - perp >= 0
        hs = (
            (ax_u, ay_u, c_u + 0.5 * (ax_u + ay_u) + 1e-4),
            (-ax_u, -ay_u, 1.0 - c_u - 0.5 * (ax_u + ay_u) + 1e-4),
            (dr_e * ax_u + ax_p, dr_e * ay_u + ay_p, rpa_e + dr_e * c_u + c_p + 0.5 * (dr_e * ax_u + ax_p + dr_e * ay_u + ay_p) + 0.02),
            (dr_e * ax_u - ax_p, dr_e * ay_u - ay_p, rpa_e + dr_e * c_u - c_p + 0.5 * (dr_e * ax_u - ax_p + dr_e * ay_u - ay_p) + 0.02),
        )
        for ea, eb, ec in hs:
            if ea > 1e-7:
                xc = (F32(-eb / ea) * ys_f) + F32(-ec / ea)
                lo = np.maximum(lo, np.ceil(xc))
            elif ea < -1e-7:
                xc = (F32(-eb / ea) * ys_f) + F32(-ec / ea)
                hi = np.minimum(hi, np.floor(xc))
            else:
                bad = (F32(eb) * ys_f + F32(ec)) < _F32_ZERO
                if bad.any():
                    hi = np.where(bad, F32(-1.0), hi)
        sx0 = lo.astype(I32)
        sx1 = hi.astype(I32)
        vr = sx1 >= sx0
        if not vr.any():
            return 0
        if not vr.all():
            vi_r = vr.nonzero()[0]
            ys_i, sx0, sx1 = ys_i[vi_r], sx0[vi_r], sx1[vi_r]
        r_nw = sx1 - sx0 + 1
        pix_tot = int(r_nw.sum())
        if pix_tot == 0:
            return 0
        p_rid = np.repeat(np.arange(len(r_nw), dtype=I32), r_nw)
        p_off = np.arange(pix_tot, dtype=I32) - np.repeat(np.cumsum(r_nw, dtype=I32) - r_nw, r_nw)
        px_i = p_off + sx0[p_rid]
        py_i = ys_i[p_rid]
        pxf = px_i.astype(F32) + _F32_HALF
        pyf = py_i.astype(F32) + _F32_HALF
        uv = pxf * F32(ax_u) + pyf * F32(ay_u) + F32(c_u)
        perp = pxf * F32(ax_p) + pyf * F32(ay_p) + F32(c_p)
        dist2_1d = perp * perp
        r_loc = np.maximum(F32(rpa) + uv * F32(rpb - rpa), F32(0.7))
        r_loc2 = r_loc * r_loc
        m = (uv >= _F32_ZERO) & (uv <= _F32_ONE) & (dist2_1d < r_loc2)
        if not m.any():
            return 0
        if not m.all():
            mi = m.nonzero()[0]
            py_i, px_i, uv, dist2_1d, r_loc2 = py_i[mi], px_i[mi], uv[mi], dist2_1d[mi], r_loc2[mi]
        lin = py_i * W + px_i
        rn2 = dist2_1d / r_loc2
        iza = F32(1.0 / za)
        izb = F32(1.0 / zb)
        z = _F32_ONE / np.maximum(iza + uv * (izb - iza), _F32_EPS6)
        z_sub = fb.zbuf.reshape(-1)[lin]
        if depth_fade:
            r_world = F32(ra) + uv * F32(rb - ra)
            df = np.minimum(np.maximum((z_sub - (z - r_world * F32(0.6))) / np.maximum(r_world * F32(1.6), F32(0.35)), _F32_ZERO), _F32_ONE)
        else:
            df = (z < z_sub).astype(F32)
        t_rad = np.maximum(_F32_ONE - rn2, _F32_ZERO)
        radial = _BEAM_RAD_LUT[(t_rad * _BEAM_RAD_SCALE + _F32_HALF).astype(I32)]
        u_orig = F32(u0) + uv * F32(u1 - u0)
        axial = (_F32_ONE - F32(0.65) * u_orig) * np.minimum(u_orig * F32(8.0) + F32(0.25), _F32_ONE)
        wv = radial * axial * df * F32(intensity)
        active = wv > F32(0.012)
        if not active.any():
            return 0
        if not active.all():
            ai = active.nonzero()[0]
            lin, wv = lin[ai], wv[ai]
        cr, cg, cb = _xyz(color)
        add_c = np.empty((len(wv), 3), F32)
        add_c[:, 0] = F32(cr) * wv
        add_c[:, 1] = F32(cg) * wv
        add_c[:, 2] = F32(cb) * wv
        fb.rgb.reshape(-1, 3)[lin] += add_c
        bright = wv > F32(0.26)
        if bright.any():
            fb.matbuf.reshape(-1)[lin[bright]] = U8(mat_id)
        return len(lin)

    xc_all, yc_all = cam._pixel_centers()
    xs = xc_all[:, x0 : x1 + 1]
    ys = yc_all[y0 : y1 + 1, :]
    dx, dy = F32(dx_f), F32(dy_f)
    inv_len2 = F32(inv_len2_f)
    sxa_f, sya_f = F32(sxa), F32(sya)
    u = ((xs - sxa_f) * dx + (ys - sya_f) * dy) * inv_len2
    in_seg = (u >= _F32_ZERO) & (u <= _F32_ONE)
    if not in_seg.any():
        return 0

    r_loc = np.maximum(F32(rpa) + u * F32(rpb - rpa), F32(0.7))
    rx = xs - (sxa_f + u * dx)
    ry = ys - (sya_f + u * dy)
    dist2 = rx * rx + ry * ry
    r_loc2 = r_loc * r_loc
    mask = in_seg & (dist2 < r_loc2)
    if not mask.any():
        return 0

    # All expensive math (division, depth fade, power) runs ONLY on 1D cone pixels!
    vy, vx = np.nonzero(mask)
    uv = u[vy, vx]
    rn2 = dist2[vy, vx] / r_loc2[vy, vx]
    iza = F32(1.0 / za)
    izb = F32(1.0 / zb)
    z = _F32_ONE / np.maximum(iza + uv * (izb - iza), _F32_EPS6)
    z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1][vy, vx]

    if depth_fade:
        r_world = F32(ra) + uv * F32(rb - ra)
        df = np.minimum(np.maximum((z_sub - (z - r_world * F32(0.6))) / np.maximum(r_world * F32(1.6), F32(0.35)), _F32_ZERO), _F32_ONE)
    else:
        df = (z < z_sub).astype(F32)

    t_rad = np.maximum(_F32_ONE - rn2, _F32_ZERO)
    radial = _BEAM_RAD_LUT[(t_rad * _BEAM_RAD_SCALE + _F32_HALF).astype(I32)]
    u_orig = F32(u0) + uv * F32(u1 - u0)
    axial = (_F32_ONE - F32(0.65) * u_orig) * np.minimum(u_orig * F32(8.0) + F32(0.25), _F32_ONE)
    wv = radial * axial * df * F32(intensity)

    active = wv > F32(0.012)
    if not active.any():
        return 0
    if not active.all():
        ai = active.nonzero()[0]
        vy, vx, wv = vy[ai], vx[ai], wv[ai]

    cr, cg, cb = _xyz(color)
    add_c = np.empty((len(wv), 3), F32)
    add_c[:, 0] = F32(cr) * wv
    add_c[:, 1] = F32(cg) * wv
    add_c[:, 2] = F32(cb) * wv
    fb.rgb[y0 : y1 + 1, x0 : x1 + 1][vy, vx] += add_c
    bright = wv > F32(0.26)
    if bright.any():
        fb.matbuf[y0 : y1 + 1, x0 : x1 + 1][vy[bright], vx[bright]] = U8(mat_id)
    return len(vy)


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


def _soften5x5(a: np.ndarray) -> np.ndarray:
    """Fast 5x5 box blur by shifted adds (edge-replicated, avoids np.pad + cumsum)."""
    h, w = a.shape[0], a.shape[1]
    if h < 3 or w < 3:
        return _box_1d(_box_1d(a, 2, axis=0), 2, axis=1)
    b = a.copy()
    b[1:] += a[:-1]
    b[2:] += a[:-2]
    b[:-1] += a[1:]
    b[:-2] += a[2:]
    b[0] += a[0] * F32(2.0)
    b[1] += a[0]
    b[-1] += a[-1] * F32(2.0)
    b[-2] += a[-1]

    c = b.copy()
    c[:, 1:] += b[:, :-1]
    c[:, 2:] += b[:, :-2]
    c[:, :-1] += b[:, 1:]
    c[:, :-2] += b[:, 2:]
    c[:, 0] += b[:, 0] * F32(2.0)
    c[:, 1] += b[:, 0]
    c[:, -1] += b[:, -1] * F32(2.0)
    c[:, -2] += b[:, -1]
    c *= F32(1.0 / 25.0)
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
    a = img if (type(img) is np.ndarray and img.dtype == F32) else np.asarray(img, F32)
    r = int(radius)
    if r < 1 or a.shape[0] < 2 or a.shape[1] < 2:
        return a.copy()
    if r == 1:
        return _soften3x3(a)
    if r == 2:
        return _soften3x3(_soften5x5(a))
    out = _box_1d(_box_1d(a, r, axis=0), r, axis=1)
    r2 = max(1, r // 2)
    if r2 == 1:
        return _soften3x3(out)
    if r2 == 2:
        return _soften5x5(out)
    return _box_1d(_box_1d(out, r2, axis=0), r2, axis=1)


def add_bloom(
    rgb: np.ndarray,
    threshold: float = 0.68,
    strength: float = 0.38,
    radius: int = 2,
) -> np.ndarray:
    """Half-res silky bloom around bright/emissive regions."""
    a = rgb if (type(rgb) is np.ndarray and rgb.dtype == F32) else np.asarray(rgb, F32)
    if strength <= 0.0 or a.shape[0] < 4 or a.shape[1] < 4:
        return a
    H, W = a.shape[:2]
    # Fast unrolled max over RGB (28x faster than np.max(a, axis=-1))
    mx = _max3(a)
    th = F32(threshold)
    if float(mx.max()) <= threshold:
        return a
    excess = np.maximum(mx - th, _F32_ZERO)
    scale = excess / np.maximum(mx, F32(1e-5))
    bright = a * scale[..., None]

    # 2x2 downsample
    h2, w2 = H // 2, W // 2
    h22, w22 = h2 * 2, w2 * 2
    sub = bright[:h22, :w22]
    small = (sub[0::2, 0::2] + sub[0::2, 1::2] + sub[1::2, 0::2] + sub[1::2, 1::2]) * F32(0.25)
    blurred = fast_blur(small, max(1, int(radius)))
    blurred *= F32(strength)

    # Exact algebraic equivalent of 2x nearest upsample + _soften3x3 computed at half-res!
    t23 = F32(2.0 / 3.0)
    t13 = F32(1.0 / 3.0)
    he = blurred * t23
    he[:, 1:] += blurred[:, :-1] * t13
    he[:, 0] += blurred[:, 0] * t13
    ho = blurred * t23
    ho[:, :-1] += blurred[:, 1:] * t13
    ho[:, -1] += blurred[:, -1] * t13

    # Vertical blend into 4 half-res sub-planes (contiguous ops), then scatter into full-res out
    u00 = he * t23
    u00[1:] += he[:-1] * t13
    u00[0] += he[0] * t13

    u10 = he * t23
    u10[:-1] += he[1:] * t13
    u10[-1] += he[-1] * t13

    u01 = ho * t23
    u01[1:] += ho[:-1] * t13
    u01[0] += ho[0] * t13

    u11 = ho * t23
    u11[:-1] += ho[1:] * t13
    u11[-1] += ho[-1] * t13

    out = a.copy()
    out[0:h22:2, 0:w22:2] += u00
    out[1:h22:2, 0:w22:2] += u10
    out[0:h22:2, 1:w22:2] += u01
    out[1:h22:2, 1:w22:2] += u11
    if H > h22:
        out[-1, 0:w22:2] += u10[-1]
        out[-1, 1:w22:2] += u11[-1]
    if W > w22:
        out[0:h22:2, -1] += u01[:, -1]
        out[1:h22:2, -1] += u11[:, -1]
        if H > h22:
            out[-1, -1] += u11[-1, -1]
    return out


def tonemap_soft(rgb: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Smooth filmic shoulder that keeps darks/midtones true and brights creamy.

    Strictly finite and bounded in `[0.0, 1.0]`.
    """
    a = rgb if (type(rgb) is np.ndarray and rgb.dtype == F32) else np.asarray(rgb, F32)
    if np.isfinite(a).all():
        x = a * F32(exposure) if exposure != 1.0 else a
    else:
        x = np.nan_to_num(a, nan=0.0, posinf=4.0, neginf=0.0)
        if exposure != 1.0:
            x = x * F32(exposure)
    x = np.maximum(x, _F32_ZERO)
    mx = _max3(x)
    mx_hi = float(mx.max())
    if mx_hi > 0.56:
        knee = F32(0.56)
        span = F32(0.44)
        inv_span = F32(1.0 / 0.44)
        mapped = np.where(x <= knee, x, knee + span * np.tanh((x - knee) * inv_span))
    else:
        mapped = x
    if mx_hi > 0.95:
        hot = ((mx - F32(0.95)) * F32(0.18)).clip(_F32_ZERO, F32(0.32))[..., None]
        lum = mapped @ _LUMA
        mmax = _max3(mapped)
        mapped = mapped + (np.maximum(lum, mmax)[..., None] - mapped) * hot
    return mapped.clip(_F32_ZERO, _F32_ONE)


_VIG_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def apply_vignette(rgb: np.ndarray, strength: float = 0.22) -> np.ndarray:
    """Gentle elliptical corner vignette."""
    a = rgb if (type(rgb) is np.ndarray and rgb.dtype == F32) else np.asarray(rgb, F32)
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
        r2 = (nx * nx + ny * ny) * _F32_HALF
        mask = (_F32_ONE - F32(strength) * r2).clip(F32(0.25), _F32_ONE)[..., None]
        _VIG_CACHE[key] = mask
    return a * mask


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
    a = rgb if (type(rgb) is np.ndarray and rgb.dtype == F32) else np.asarray(rgb, F32)
    z = zbuf if (type(zbuf) is np.ndarray and zbuf.dtype == F32) else np.asarray(zbuf, F32)
    fcol = v3(fog_col)
    _, ry, _ = cam.ray_dirs()

    sky = z >= F32(1e5)
    z_eff = np.where(sky, F32(far_dist * 2.0), np.maximum(z, _F32_ZERO))
    yw = F32(cam._py) + ry * z_eff
    h_att = np.exp(-np.maximum(yw, _F32_ZERO) * F32(height_falloff))
    inv_far2 = F32(1.0 / (max(far_dist, 1.0) ** 2))
    # Combine tm * tu = exp(-(density*z_eff*h_att + z_eff^2 / far_dist^2)) into ONE exp!
    trans = np.exp(-(F32(density) * z_eff * h_att + z_eff * z_eff * inv_far2))
    if skip_sky:
        trans = np.where(sky, _F32_ONE, trans)
    t3 = trans[..., None]
    return a * t3 + fcol * (_F32_ONE - t3)


# -----------------------------------------------------------------------------
# Semantic StasisKit-grade ASCII & Half-Block Blitter + Temporal Hysteresis
# -----------------------------------------------------------------------------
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
_MAT_PRI = np.array(
    [0, 2, 3, 4, 5, 6, 3, 4, 8, 9, 10, 11],  # SKY..STAR
    dtype=U8,
)
_MAT_EDGE_OK = np.array(
    [False, False, False, False, True, True, False, True, True, False, False, False],
    dtype=bool,
)
_MAT_CALM = np.array(
    [True, False, True, False, False, False, True, True, False, False, False, False],
    dtype=bool,
)

_INK_LUT = np.full(0x2740, F32(0.16), F32)
_INK_LUT[ord(" ")] = _F32_ZERO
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
_ORD_UPPER_HALF = np.uint32(ord("▀"))

# Precomputed LUT for m ** -0.38 (m in [0, 1]) -> replaces slow np.power every frame!
_BOOST_N = 1024
_BOOST_X = np.linspace(0.0, 1.0, _BOOST_N, dtype=F32)
_BOOST_LUT = np.where(_BOOST_X > F32(1e-4), np.power(np.maximum(_BOOST_X, F32(1e-4)), F32(-0.38)), _F32_ZERO).astype(F32)
_GAMMA_LUTS: dict[int, np.ndarray] = {}


def _gamma_lut(gamma: float) -> np.ndarray:
    key = int(round(gamma * 1000.0))
    lut = _GAMMA_LUTS.get(key)
    if lut is None:
        if len(_GAMMA_LUTS) > 16:
            _GAMMA_LUTS.clear()
        lut = np.power(_BOOST_X, F32(gamma)).astype(F32)
        _GAMMA_LUTS[key] = lut
    return lut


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
        rgb = fb if (type(fb) is np.ndarray and fb.dtype == F32) else np.asarray(fb, F32)
        zbuf = None
        matbuf = None

    if rgb is None or rgb.ndim != 3 or rgb.shape[0] < 2 or rgb.shape[1] < 1:
        return None

    rows = min(cv.h, rgb.shape[0] // 2)
    cols = min(cv.w, rgb.shape[1])
    if rows <= 0 or cols <= 0:
        return None

    sub_raw = rgb[: rows * 2, :cols, :3]
    if np.isfinite(sub_raw).all():
        sub = sub_raw.clip(_F32_ZERO, _F32_ONE)
    else:
        sub = np.nan_to_num(sub_raw, nan=0.0, posinf=1.0, neginf=0.0).clip(_F32_ZERO, _F32_ONE)
    top = sub[0::2]
    bot = sub[1::2]

    dch = cv.ch[:rows, :cols]
    dfg = cv.fg[:rows, :cols]
    dbg = cv.bg[:rows, :cols]

    # --- Half-block mode ---
    if mode == "blocks":
        same = _max3(np.abs(top - bot)) < F32(0.012)
        ch_u = np.where(same, _ORD_SPACE, _ORD_UPPER_HALF)
        ch_out = ch_u.view("<U1")
        fg_out = top
        bg_out = np.where(same[..., None], (top + bot) * _F32_HALF, bot)

        if (
            hold_tol > 0.0
            and held is not None
            and held[0] == "blocks"
            and held[1].shape == ch_out.shape
        ):
            _, hch, hfg, hbg, _ = held
            ctop = np.where(same[..., None], bg_out, fg_out)
            h_is_blk = hch.view(np.uint32) == _ORD_UPPER_HALF
            htop = np.where(h_is_blk[..., None], hfg, hbg)
            ht = F32(hold_tol)
            changed = (_max3(np.abs(ctop - htop)) > ht) | (_max3(np.abs(bg_out - hbg)) > ht)
            if changed.any():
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
    c = (top + bot) * _F32_HALF
    m = _max3(c)
    lum = c @ _LUMA
    raw = (F32(0.55) * lum + F32(0.45) * m).clip(_F32_ZERO, _F32_ONE)

    if matbuf is not None:
        mt = np.minimum(matbuf[: rows * 2 : 2, :cols], U8(_NUM_MATS - 1))
        mb = np.minimum(matbuf[1 : rows * 2 : 2, :cols], U8(_NUM_MATS - 1))
        cm = np.where(_MAT_PRI[mt] >= _MAT_PRI[mb], mt, mb)
    else:
        cm = np.full((rows, cols), U8(MAT_TERRAIN), U8)

    fl_f = max(0.0, min(0.92, float(floor)))
    fl = F32(fl_f)
    inv_span = F32(1.0 / max(1e-5, 1.0 - fl_f))
    v_lin = ((raw - fl) * inv_span).clip(_F32_ZERO, _F32_ONE)
    glut = _gamma_lut(float(gamma))
    v = glut[(v_lin * F32(_BOOST_N - 1)).astype(I32)]

    # Calm sky: keep smooth gradients blank, only mark genuine local bright stars/peaks
    is_sky = cm == U8(MAT_SKY)
    if is_sky.any():
        if rows > 2 and cols > 2:
            up = np.empty_like(raw); up[0] = raw[0]; up[1:] = raw[:-1]
            dn = np.empty_like(raw); dn[-1] = raw[-1]; dn[:-1] = raw[1:]
            lt = np.empty_like(raw); lt[:, 0] = raw[:, 0]; lt[:, 1:] = raw[:, :-1]
            rt = np.empty_like(raw); rt[:, -1] = raw[:, -1]; rt[:, :-1] = raw[:, 1:]
            around = np.maximum(np.maximum(up, dn), np.maximum(lt, rt))
            peak = ((raw - around * F32(1.05)) * F32(4.2)).clip(_F32_ZERO, _F32_ONE)
            v = np.where(is_sky, peak, v)
        else:
            v = np.where(is_sky, _F32_ZERO, v)

    # Calm water/snow/road: raise glyph floor slightly so smooth regions stay serene truecolor
    is_calm = _MAT_CALM[cm] & (~is_sky)
    if is_calm.any():
        if rows > 2 and cols > 2:
            sm = _soften3x3(raw)
            local_pop = ((raw - sm) * F32(2.8)).clip(_F32_ZERO, F32(0.65))
        else:
            local_pop = _F32_ZERO
        v_calm = ((v - F32(0.14)) * F32(1.12) + local_pop).clip(_F32_ZERO, _F32_ONE)
        v = np.where(is_calm, v_calm, v)

    # Level hysteresis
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
        move = (cm != prev_cm) | (np.abs(raw - prev_raw) > F32(0.13)) | (np.abs(x_lvl - prev_lvl) > F32(0.60))
        lvl = np.where(move, np.rint(x_lvl), prev_lvl)
    else:
        lvl = np.rint(x_lvl)
    li = lvl.astype(I32).clip(0, n_lvl - 1)

    if ra is not None:
        glyphs = np.where(is_sky & (li == 0), _ORD_SPACE, ra[li])
    else:
        glyphs = _MAT_GLYPHS[cm, li]

    # Clean silhouette edge strokes (/ \ | -) ONLY on strong depth/material edges
    es = float(edge_strength)
    if es > 0.0 and rows > 2 and cols > 2:
        edge_ok = _MAT_EDGE_OK[cm]
        if edge_ok.any():
            if zbuf is not None:
                zc = np.minimum(zbuf[: rows * 2 : 2, :cols], zbuf[1 : rows * 2 : 2, :cols])
                lz = np.log1p(zc.clip(_F32_ZERO, F32(180.0)))
                dzx = np.empty_like(lz)
                dzx[:, 1:-1] = (lz[:, 2:] - lz[:, :-2]) * _F32_HALF
                dzx[:, 0] = (lz[:, 1] - lz[:, 0]) * _F32_HALF
                dzx[:, -1] = (lz[:, -1] - lz[:, -2]) * _F32_HALF
                dzy = np.empty_like(lz)
                dzy[1:-1, :] = (lz[2:, :] - lz[:-2, :]) * _F32_HALF
                dzy[0, :] = (lz[1, :] - lz[0, :]) * _F32_HALF
                dzy[-1, :] = (lz[-1, :] - lz[-2, :]) * _F32_HALF
                zmag = np.sqrt(dzx * dzx + dzy * dzy)
            else:
                dzx = dzy = zmag = np.zeros((rows, cols), F32)

            gvx = np.empty_like(v)
            gvx[:, 1:-1] = (v[:, 2:] - v[:, :-2]) * _F32_HALF
            gvx[:, 0] = (v[:, 1] - v[:, 0]) * _F32_HALF
            gvx[:, -1] = (v[:, -1] - v[:, -2]) * _F32_HALF
            gvy = np.empty_like(v)
            gvy[1:-1, :] = (v[2:, :] - v[:-2, :]) * _F32_HALF
            gvy[0, :] = (v[1, :] - v[0, :]) * _F32_HALF
            gvy[-1, :] = (v[-1, :] - v[-2, :]) * _F32_HALF
            vmag = np.sqrt(gvx * gvx + gvy * gvy)

            use_z = zmag * F32(0.9) >= vmag
            gx = np.where(use_z, dzx, gvx)
            gy = np.where(use_z, dzy, gvy) * F32(0.55)
            mag = np.maximum(zmag * F32(0.95), vmag * F32(0.85))

            thresh = F32(max(0.28, min(1.4, 0.42 / max(es, 0.08))))
            is_edge = edge_ok & (mag > thresh) & (raw > fl * F32(1.2)) & (raw < F32(0.93))
            if is_edge.any():
                # Only compute orientation on actual edge pixels!
                ey, ex = np.nonzero(is_edge)
                gxe, gye = gx[ey, ex], gy[ey, ex]
                ax, ay = np.abs(gxe), np.abs(gye)
                eg = np.where(
                    ay > ax * F32(1.9),
                    _ORD_DASH,
                    np.where(
                        ax > ay * F32(1.9),
                        _ORD_BAR,
                        np.where(gxe * gye > _F32_ZERO, _ORD_SLASH, _ORD_BACK),
                    ),
                )
                glyphs = glyphs.copy()
                glyphs[ey, ex] = eg

    ch_out = glyphs.astype(np.uint32, copy=False).view("<U1")

    # Ink-compensated foreground & background colors using fast LUT for m**-0.38
    boost = _BOOST_LUT[(m * F32(_BOOST_N - 1)).astype(I32)]
    fg_out = (c * boost[..., None]).clip(_F32_ZERO, _F32_ONE)

    ink = _INK_LUT[np.minimum(glyphs, len(_INK_LUT) - 1)]
    dim = np.where(
        glyphs == _ORD_SPACE,
        _F32_ONE,
        ((_F32_ONE - ink * boost) / np.maximum(_F32_ONE - ink, F32(0.2))).clip(F32(bgfill), _F32_ONE),
    )
    bg_out = (c * dim[..., None]).clip(_F32_ZERO, _F32_ONE)

    state = (lvl.astype(F32), cm, raw)

    if can_hold and hold_tol > 0.0:
        _, hch, hfg, hbg, _ = held
        ch_u = ch_out.view(np.uint32)
        hch_u = hch.view(np.uint32)
        changed = (
            (ch_u != hch_u)
            | (_max3(np.abs(bg_out - hbg)) > F32(hold_tol))
            | ((_max3(np.abs(fg_out - hfg)) > F32(hold_fg_tol)) & (ch_u != _ORD_SPACE))
        )
        if changed.any():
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
    "draw_capsules_batch",
    "draw_ellipsoids_batch",
    "draw_line_3d",
    "draw_volumetric_beam_3d",
    "fast_blur",
    "add_bloom",
    "tonemap_soft",
    "apply_vignette",
    "apply_height_fog",
    "blit_semantic",
]
