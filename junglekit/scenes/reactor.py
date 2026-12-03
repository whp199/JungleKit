# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bass Reactor — 3D raymarched plasma torus, Lissajous scope & Tidal Euclidean ring."""

from __future__ import annotations

import math
import numpy as np

from .base import Scene

_PALETTES = {
    "plasma_ring": {
        "bg": np.array([0.010, 0.012, 0.032], np.float32),
        "torus_a": np.array([0.10, 0.84, 1.00], np.float32),
        "torus_b": np.array([0.88, 0.20, 0.96], np.float32),
        "core": np.array([1.00, 0.86, 0.48], np.float32),
        "core_rim": np.array([1.00, 0.34, 0.58], np.float32),
        "ring": np.array([0.24, 0.92, 1.00], np.float32),
        "ring_hot": np.array([1.00, 0.82, 0.28], np.float32),
        "fft": np.array([0.52, 0.42, 1.00], np.float32),
        "scope": np.array([0.42, 1.00, 0.84], np.float32),
        "grid": 0.14,
    },
    "acid_torus": {
        "bg": np.array([0.008, 0.018, 0.010], np.float32),
        "torus_a": np.array([0.56, 1.00, 0.14], np.float32),
        "torus_b": np.array([1.00, 0.92, 0.16], np.float32),
        "core": np.array([1.00, 0.42, 0.10], np.float32),
        "core_rim": np.array([1.00, 0.86, 0.22], np.float32),
        "ring": np.array([0.48, 1.00, 0.26], np.float32),
        "ring_hot": np.array([1.00, 0.44, 0.12], np.float32),
        "fft": np.array([0.14, 0.92, 0.68], np.float32),
        "scope": np.array([0.22, 1.00, 0.96], np.float32),
        "grid": 0.16,
    },
    "monochrome_scope": {
        "bg": np.array([0.004, 0.014, 0.008], np.float32),
        "torus_a": np.array([0.26, 0.96, 0.56], np.float32),
        "torus_b": np.array([0.74, 1.00, 0.84], np.float32),
        "core": np.array([0.88, 1.00, 0.92], np.float32),
        "core_rim": np.array([0.32, 1.00, 0.62], np.float32),
        "ring": np.array([0.28, 0.92, 0.56], np.float32),
        "ring_hot": np.array([0.92, 1.00, 0.95], np.float32),
        "fft": np.array([0.22, 0.82, 0.48], np.float32),
        "scope": np.array([0.68, 1.00, 0.82], np.float32),
        "grid": 0.26,
    },
}


def _rot_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _euclid_pulses(k: int, n: int) -> set[int]:
    """Compute Euclidean (Bjorklund) onset indices for k pulses in n steps."""
    if n <= 0 or k <= 0:
        return set()
    k = min(k, n)
    return {int((i * n) // k) for i in range(k)}


def _draw_scope_poly(px: np.ndarray, xs_pts: np.ndarray, ys_pts: np.ndarray,
                     color: np.ndarray, thickness: float, closed: bool = False) -> None:
    """Fast bounded anti-aliased additive polyline for crisp oscilloscope traces."""
    H, W, _ = px.shape
    n = len(xs_pts)
    if n < 2:
        return
    inv_sig2 = 1.0 / (thickness * thickness * 0.75 + 1e-5)
    pad = int(math.ceil(thickness + 1.5))
    count = n if closed else (n - 1)
    for i in range(count):
        j = (i + 1) % n
        x0, y0 = float(xs_pts[i]), float(ys_pts[i])
        x1, y1 = float(xs_pts[j]), float(ys_pts[j])
        bx0 = max(0, int(math.floor(min(x0, x1))) - pad)
        bx1 = min(W, int(math.ceil(max(x0, x1))) + pad + 1)
        by0 = max(0, int(math.floor(min(y0, y1))) - pad)
        by1 = min(H, int(math.ceil(max(y0, y1))) + pad + 1)
        if bx0 >= bx1 or by0 >= by1:
            continue
        dx = x1 - x0
        dy = y1 - y0
        len2 = dx * dx + dy * dy + 1e-6
        gx = np.arange(bx0, bx1, dtype=np.float32)[None, :]
        gy = np.arange(by0, by1, dtype=np.float32)[:, None]
        t = np.clip(((gx - x0) * dx + (gy - y0) * dy) / len2, 0.0, 1.0)
        d2 = (gx - (x0 + t * dx)) ** 2 + (gy - (y0 + t * dy)) ** 2
        w = np.exp(-d2 * inv_sig2)
        px[by0:by1, bx0:bx1] += w[..., None] * color


class ReactorScene(Scene):
    key = "reactor"
    title = "Bass Reactor"
    subtitle = "3D plasma torus, Lissajous scope & Tidal beat ring"
    default_genre = "drill"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.14
    gamma = 0.92
    floor = 0.04
    edges = True
    variants = ("plasma_ring", "acid_torus", "monochrome_scope")
    variant_labels = ("Plasma Ring", "Acid Torus", "Monochrome Scope")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not hasattr(self, "rng") or self.rng is None:
            self.rng = np.random.default_rng(303)

        self._rot_x = 0.52
        self._rot_y = 0.0
        self._rot_z = 0.25
        self._tilt_phase = 0.4
        self._spin_kick = 0.0
        self._eq_smooth = np.full(16, 0.18, dtype=np.float32)

        self._cache_shape = (0, 0)
        self._u = None
        self._v = None
        self._r_scr = None
        self._ang_cw = None
        self._rd = None
        self._scale = 1.0

    def _ensure_grid(self, H: int, W: int) -> None:
        if self._cache_shape == (H, W):
            return
        self._cache_shape = (H, W)
        scale = max(1.0, min(W, H) * 0.5)
        self._scale = scale
        xs = (np.arange(W, dtype=np.float32) + 0.5 - W * 0.5) / scale
        ys = (np.arange(H, dtype=np.float32) + 0.5 - H * 0.5) / scale
        u = np.broadcast_to(xs[None, :], (H, W))
        v = np.broadcast_to(ys[:, None], (H, W))
        self._u = u.astype(np.float32)
        self._v = v.astype(np.float32)
        self._r_scr = np.hypot(u, v).astype(np.float32)
        # Clockwise angle starting from 12 o'clock (0 .. 2*pi)
        self._ang_cw = (np.arctan2(u, -v) % math.tau).astype(np.float32)

        # Normalized camera ray directions for 3D raymarching (y-up)
        fov = 1.68
        dx = self._u
        dy = -self._v
        dz = np.full((H, W), fov, dtype=np.float32)
        inv_l = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
        self._rd = np.stack([dx * inv_l, dy * inv_l, dz * inv_l], axis=-1).astype(np.float32)

    def keep_clear(self):
        # Keep the center circular reactor aperture unobstructed by speech bubbles
        if self.w >= 44 and self.h >= 16:
            rad_x = int(min(self.w * 0.32, self.h * 0.72))
            rad_y = int(self.h * 0.36)
            return (
                max(0, self.w // 2 - rad_x),
                max(0, self.h // 2 - rad_y),
                min(self.w, rad_x * 2),
                min(self.h, rad_y * 2),
            )
        return None

    def update(self, dt: float, telem=None) -> None:
        dt = float(min(max(dt, 0.0), 0.1))
        self.t = getattr(self, "t", 0.0) + dt

        energy = float(getattr(telem, "energy", 0.45)) if telem else 0.45
        snare = float(getattr(telem, "snare_env", 0.0)) if telem else 0.0
        brk_spd = float(getattr(telem, "break_speed", 1.0)) if telem else 1.0
        brk_rev = bool(getattr(telem, "break_reversed", False)) if telem else False

        dir_sign = -1.0 if brk_rev else 1.0
        self._spin_kick = max(self._spin_kick * math.exp(-8.0 * dt), snare * 1.4)
        spd = (0.75 + 0.95 * energy + 0.45 * abs(brk_spd) + self._spin_kick) * dir_sign
        # Smooth 3D gyroscopic precession: always displays the 3D torus aperture & pulsing bass core!
        self._tilt_phase += dt * 0.72 * spd
        tilt_amp = 0.62 + 0.14 * math.sin(self._tilt_phase * 0.43)
        self._rot_x = tilt_amp * math.sin(self._tilt_phase)
        self._rot_y = tilt_amp * math.cos(self._tilt_phase)
        self._rot_z += dt * 0.65 * spd

        bands = getattr(telem, "fft_bands", None) if telem else None
        if bands is not None and len(bands) >= 16:
            b = np.clip(np.asarray(bands[:16], dtype=np.float32), 0.0, 1.0)
        else:
            idx = np.arange(16, dtype=np.float32)
            b = np.clip(0.25 + 0.45 * np.sin(self.t * 3.1 + idx * 0.6) ** 2, 0.0, 1.0)
        atk = min(1.0, dt * 24.0)
        rel = min(1.0, dt * 8.0)
        self._eq_smooth = np.where(
            b > self._eq_smooth,
            self._eq_smooth + (b - self._eq_smooth) * atk,
            self._eq_smooth + (b - self._eq_smooth) * rel,
        )

    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W, _ = px.shape
        if H <= 0 or W <= 0:
            return px
        self._ensure_grid(H, W)

        vname = self.variants[int(getattr(self, "variant", 0)) % len(self.variants)]
        P = _PALETTES[vname]
        t = self.t

        kick = float(getattr(telem, "kick_env", 0.0)) if telem else 0.0
        snare = float(getattr(telem, "snare_env", 0.0)) if telem else 0.0
        sub = float(getattr(telem, "sub_env", 0.30)) if telem else 0.30
        bass = float(getattr(telem, "bass_env", 0.30)) if telem else 0.30
        bass_hz = float(getattr(telem, "bass_pitch_hz", 55.0)) if telem else 55.0
        lead = float(getattr(telem, "lead_env", 0.20)) if telem else 0.20
        energy = float(getattr(telem, "energy", 0.45)) if telem else 0.45
        cycle_phase = float(getattr(telem, "cycle_phase", (t * 0.7) % 1.0)) if telem else ((t * 0.7) % 1.0)
        beat_phase = float(getattr(telem, "beat_phase", (t * 2.8) % 1.0)) if telem else ((t * 2.8) % 1.0)
        stereo_w = float(getattr(telem, "stereo_width", 0.55)) if telem else 0.55
        n_slices = max(4, min(16, int(getattr(telem, "break_slice_count", 8) or 8))) if telem else 8

        u = self._u
        v = self._v
        r_scr = self._r_scr
        ang = self._ang_cw

        # ------------------------------------------------------------------
        # 1. Reactor Chamber Background & Polar Scope Graticule
        # ------------------------------------------------------------------
        img = np.empty((H, W, 3), dtype=np.float32)
        radial_bg = np.exp(-r_scr * r_scr * 1.45) * (0.20 + 0.28 * sub + 0.18 * kick)
        img[:] = P["bg"]
        img += P["torus_a"] * (radial_bg * 0.22)[..., None]

        # Subtle polar oscilloscope graticule (crosshairs + range circles)
        px_tol = max(0.014, 1.05 / self._scale)
        cross = np.exp(-((np.minimum(np.abs(u), np.abs(v)) / (px_tol * 0.85)) ** 2))
        ring_grat = np.exp(-((np.abs(r_scr - 0.46) / (px_tol * 0.9)) ** 2)) + np.exp(
            -((np.abs(r_scr - 0.70) / (px_tol * 0.9)) ** 2)
        )
        grat_mask = np.clip(cross * 0.45 + ring_grat * 0.65, 0.0, 1.0) * (r_scr < 0.98)
        img += P["ring"] * (grat_mask * P["grid"])[..., None]

        # ------------------------------------------------------------------
        # 2. Vectorized Raymarched 3D Rotating Plasma Torus + Pulsing Bass Core
        # ------------------------------------------------------------------
        R_maj = float(0.98 + 0.13 * sub + 0.05 * kick)
        r_min = float(0.27 + 0.075 * bass + 0.03 * sub)
        r_core = float(0.30 + 0.19 * sub + 0.12 * kick)
        r_bound = R_maj + r_min + 0.18

        cam_z = -3.45
        ro_world = np.array([0.0, 0.0, cam_z], dtype=np.float32)
        rot = _rot_matrix(self._rot_x, self._rot_y, self._rot_z)
        # World -> torus local frame (R^T)
        rot_t = rot.T
        ro_loc = rot_t @ ro_world

        # Fast analytical bounding-sphere ray culling!
        # Since ro_world = (0, 0, cam_z), b = ro . rd = cam_z * rd_z, c = cam_z^2 - r_bound^2
        rd_z = self._rd[..., 2]
        b_sph = cam_z * rd_z
        c_sph = cam_z * cam_z - r_bound * r_bound
        disc = b_sph * b_sph - c_sph
        active_mask = disc > 0.0

        if np.any(active_mask):
            rd_act = self._rd[active_mask]  # (N, 3)
            # Rotate active rays into local space once
            rd_loc = rd_act @ rot  # equivalent to (rot_t @ rd.T).T
            sqrt_disc = np.sqrt(disc[active_mask])
            t_start = np.maximum(0.0, -b_sph[active_mask] - sqrt_disc)
            t_max = -b_sph[active_mask] + sqrt_disc

            n_rays = rd_loc.shape[0]
            t_ray = t_start.copy()
            min_dt = np.full(n_rays, 10.0, dtype=np.float32)
            min_dc = np.full(n_rays, 10.0, dtype=np.float32)
            hit = np.zeros(n_rays, dtype=bool)
            hit_core = np.zeros(n_rays, dtype=bool)

            # 22 vectorized sphere-trace iterations starting right at bounding sphere entry
            rx0, ry0, rz0 = float(ro_loc[0]), float(ro_loc[1]), float(ro_loc[2])
            dx = rd_loc[:, 0]
            dy = rd_loc[:, 1]
            dz = rd_loc[:, 2]

            for _ in range(22):
                px_l = rx0 + dx * t_ray
                py_l = ry0 + dy * t_ray
                pz_l = rz0 + dz * t_ray

                q_len = np.hypot(px_l, py_l)
                d_torus = np.hypot(q_len - R_maj, pz_l) - r_min
                r_p = np.sqrt(px_l * px_l + py_l * py_l + pz_l * pz_l)
                d_core = r_p - r_core

                min_dt = np.minimum(min_dt, np.maximum(d_torus, 0.0))
                min_dc = np.minimum(min_dc, np.maximum(d_core, 0.0))

                d_min = np.minimum(d_torus, d_core)
                newly_hit = (~hit) & (d_min < 0.009)
                if np.any(newly_hit):
                    hit |= newly_hit
                    hit_core |= newly_hit & (d_core < d_torus)

                # Advance only unhit rays still inside bounding sphere
                step_mask = (~hit) & (t_ray < t_max)
                if not np.any(step_mask):
                    break
                t_ray[step_mask] += d_min[step_mask]

            # Volumetric plasma halo accumulated from minimum ray distance (zero extra SDF calls!)
            col_act = np.zeros((n_rays, 3), dtype=np.float32)
            aura_t = np.exp(-min_dt * (7.5 - 1.5 * bass)) * (0.34 + 0.30 * bass + 0.22 * energy)
            aura_c = np.exp(-min_dc * (6.2 - 1.8 * sub)) * (0.45 + 0.55 * sub + 0.35 * kick)
            col_act += P["torus_a"] * (aura_t * 0.55)[..., None] + P["torus_b"] * (aura_t * 0.45)[..., None]
            col_act += P["core_rim"] * (aura_c * 0.65)[..., None]

            # Analytical surface shading for hit rays
            if np.any(hit):
                hx = rx0 + dx[hit] * t_ray[hit]
                hy = ry0 + dy[hit] * t_ray[hit]
                hz = rz0 + dz[hit] * t_ray[hit]
                h_is_core = hit_core[hit]

                # Analytical surface normal in local frame
                # Core normal = normalize(p)
                r_hp = np.sqrt(hx * hx + hy * hy + hz * hz) + 1e-6
                nc_x, nc_y, nc_z = hx / r_hp, hy / r_hp, hz / r_hp

                # Torus normal = normalize(p - nearest_ring_point)
                hq = np.hypot(hx, hy) + 1e-6
                cx_t = hx * (R_maj / hq)
                cy_t = hy * (R_maj / hq)
                ntx, nty, ntz = hx - cx_t, hy - cy_t, hz
                nt_len = np.sqrt(ntx * ntx + nty * nty + ntz * ntz) + 1e-6
                nt_x, nt_y, nt_z = ntx / nt_len, nty / nt_len, ntz / nt_len

                nx = np.where(h_is_core, nc_x, nt_x)
                ny = np.where(h_is_core, nc_y, nt_y)
                nz = np.where(h_is_core, nc_z, nt_z)

                # View direction toward camera (-rd_loc) & directional key light in local frame
                vx_l, vy_l, vz_l = -dx[hit], -dy[hit], -dz[hit]
                key_w = np.array([0.52, 0.68, -0.52], dtype=np.float32)
                key_w /= float(np.linalg.norm(key_w))
                key_l = rot_t @ key_w

                ndotv = np.clip(nx * vx_l + ny * vy_l + nz * vz_l, 0.0, 1.0)
                ndotl = np.clip(nx * float(key_l[0]) + ny * float(key_l[1]) + nz * float(key_l[2]), 0.0, 1.0)
                fresnel = np.power(1.0 - ndotv, 2.2)

                # Half-vector specular highlight for razor-crisp metallic/plasma sheen
                hl_x, hl_y, hl_z = vx_l + float(key_l[0]), vy_l + float(key_l[1]), vz_l + float(key_l[2])
                hl_len = np.sqrt(hl_x * hl_x + hl_y * hl_y + hl_z * hl_z) + 1e-6
                spec = np.power(np.clip((nx * hl_x + ny * hl_y + nz * hl_z) / hl_len, 0.0, 1.0), 18.0)

                # Toroidal & poloidal swirling plasma energy veins
                phi = np.arctan2(hy, hx)
                theta = np.arctan2(hz, hq - R_maj)
                pitch_warp = np.clip((bass_hz - 40.0) / 80.0, 0.0, 2.0)
                vein_1 = 0.5 + 0.5 * np.sin(5.0 * phi - 3.0 * theta - cycle_phase * math.tau * 2.0 - t * 2.5)
                vein_2 = 0.5 + 0.5 * np.cos(8.0 * theta + 2.0 * phi + t * (3.2 + pitch_warp))
                plasma_rib = np.power(vein_1, 3.0) * 0.72 + np.power(vein_2, 4.0) * 0.55

                # Torus shaded color (high contrast rim + dark belly -> awesome Sobel edge strokes!)
                torus_base = P["torus_a"] * (1.0 - vein_1[..., None]) + P["torus_b"] * vein_1[..., None]
                torus_col = (
                    torus_base * (0.14 + 0.68 * ndotl + 0.52 * plasma_rib * (0.55 + 0.65 * bass))[..., None]
                    + (P["torus_b"] * 0.5 + np.array([0.5, 0.5, 0.5], np.float32)) * (fresnel * (0.85 + 0.45 * snare))[..., None]
                    + np.array([1.0, 1.0, 1.0], np.float32) * (spec * 0.72)[..., None]
                )

                # Bass core shaded color (incandescent pulsing plasma heart)
                core_pat = 0.5 + 0.5 * np.sin(hx * 11.0 + t * 4.0) * np.cos(hy * 11.0 - t * 3.5) * np.sin(hz * 11.0)
                core_col = (
                    P["core"] * (0.48 + 0.52 * ndotl + 0.45 * sub + 0.35 * kick + 0.30 * core_pat)[..., None]
                    + P["core_rim"] * (fresnel * 0.95)[..., None]
                    + np.array([1.0, 1.0, 1.0], np.float32) * (spec * 0.65 + 0.28 * kick)[..., None]
                )

                surf_col = np.where(h_is_core[..., None], core_col, torus_col)
                # Blend surface cleanly over halo
                col_act[hit] = surf_col + P["core_rim"] * (aura_c[hit] * 0.18)[..., None]

            img[active_mask] += col_act

        # ------------------------------------------------------------------
        # 3. Concentric Geometric Tidal Cycle & Euclidean Beat Ring
        # ------------------------------------------------------------------
        ring_r = 0.77
        ring_w = max(0.016, 1.15 / self._scale)

        # Base containment ring
        ring_base = np.exp(-((r_scr - ring_r) / ring_w) ** 2)
        img += P["ring"] * (ring_base * (0.28 + 0.18 * beat_phase))[..., None]

        # Tidal Cycle sweeping progress arc (0 .. cycle_phase * 2*pi)
        sweep_end = max(0.02, cycle_phase * math.tau)
        in_sweep = ang <= sweep_end
        arc_bright = np.exp(-((r_scr - ring_r) / (ring_w * 1.45)) ** 2) * in_sweep.astype(np.float32)
        # Brighter near the leading scan head
        ang_trail = np.exp(-np.maximum(0.0, sweep_end - ang) / 1.1)
        img += P["ring"] * (arc_bright * (0.38 + 0.68 * ang_trail))[..., None]

        # Leading cycle phase scanner beacon dot
        head_u = math.sin(sweep_end) * ring_r
        head_v = -math.cos(sweep_end) * ring_r
        d_head = np.hypot(u - head_u, v - head_v)
        head_glow = np.exp(-(d_head / max(0.032, 2.2 / self._scale)) ** 2)
        img += (P["ring_hot"] * 0.65 + np.array([0.45, 0.45, 0.45], np.float32)) * (head_glow * 1.15)[..., None]

        # Euclidean & Beat Subdivision Nodes around the ring
        k_euclid = 5 if n_slices <= 8 else 7
        euclid_set = _euclid_pulses(k_euclid, n_slices)
        active_step = int(cycle_phase * n_slices) % n_slices
        node_rad = max(0.024, 1.7 / self._scale)
        for i in range(n_slices):
            a_i = (i / float(n_slices)) * math.tau
            nu = math.sin(a_i) * ring_r
            nv = -math.cos(a_i) * ring_r
            dn = np.hypot(u - nu, v - nv)
            is_cur = (i == active_step)
            is_euc = (i in euclid_set)
            sz = node_rad * (1.45 if is_cur else (1.10 if is_euc else 0.72))
            dot = np.exp(-(dn / sz) ** 2)
            if is_cur:
                ncol = P["ring_hot"] * (1.0 + 0.45 * kick + 0.35 * snare)
            elif is_euc:
                ncol = P["ring"] * (0.72 + 0.35 * (1.0 - beat_phase))
            else:
                ncol = P["ring"] * 0.30
            img += ncol * dot[..., None]

        # Outer 16-Band Radial Spectrum Arcs (fft_bands)
        fft_inner = 0.83
        fft_max_len = 0.165
        # Quantize angle into 16 clean angular bins with crisp gaps
        ang_bin_f = (ang / math.tau) * 16.0
        bin_idx = np.clip(ang_bin_f.astype(np.int32), 0, 15)
        bin_frac = ang_bin_f - np.floor(ang_bin_f)
        in_bar_ang = (bin_frac > 0.14) & (bin_frac < 0.86)
        bar_len = 0.025 + self._eq_smooth[bin_idx] * fft_max_len
        in_bar_rad = (r_scr >= fft_inner) & (r_scr <= fft_inner + bar_len)
        fft_mask = in_bar_ang & in_bar_rad
        if np.any(fft_mask):
            bar_rel = np.clip((r_scr - fft_inner) / np.maximum(bar_len, 1e-4), 0.0, 1.0)
            fft_col = P["fft"] * (1.0 - bar_rel[..., None]) + P["ring_hot"] * bar_rel[..., None]
            bar_gain = 0.65 + 0.55 * self._eq_smooth[bin_idx] + 0.25 * kick
            img[fft_mask] += (fft_col * bar_gain[..., None])[fft_mask]

        # ------------------------------------------------------------------
        # 4. Crisp Stereo Lissajous & Oscilloscope Waveform Trace (telem.waveform)
        # ------------------------------------------------------------------
        wf = getattr(telem, "waveform", None) if telem else None
        if wf is None or len(wf) < 4:
            tt = np.linspace(0.0, math.tau, 64, dtype=np.float32)
            wf_arr = (0.55 * np.sin(tt * 2.0 + t * 5.0) + 0.30 * np.sin(tt * 5.0 - t * 3.0)).astype(np.float32)
        else:
            wf_arr = np.clip(np.asarray(wf, dtype=np.float32), -1.2, 1.2)

        if H >= 12 and W >= 16:
            cx, cy = W * 0.5, H * 0.5
            # Stereo quadrature phase-shifted pair for glowing Lissajous figure
            shift_q = max(2, len(wf_arr) // 5)
            ch_l = wf_arr
            ch_r = np.roll(wf_arr, -shift_q)
            width_k = float(np.clip(0.32 + 0.85 * stereo_w + 0.30 * lead, 0.25, 1.1))
            # Rotate (L, R) by 45 deg into classic M/S Lissajous axes
            lx = (ch_l - ch_r * width_k) * 0.62
            ly = (ch_l + ch_r * width_k) * 0.62
            lis_rad = self._scale * (0.44 + 0.12 * bass + 0.06 * energy)
            px_lx = cx + lx * lis_rad
            px_ly = cy - ly * lis_rad
            scope_th = max(0.56, min(W, H) * 0.0082)
            scope_col = P["scope"] * (0.56 + 0.34 * energy + 0.24 * lead)
            _draw_scope_poly(img, px_lx, px_ly, scope_col, scope_th, closed=False)

            # Crisp horizontal flanking oscilloscope ribbons across left/right sides (if wide enough)
            if W >= 48:
                # Draw subtle full-width horizontal oscilloscope trace along equator
                x_src = np.linspace(0.0, 1.0, len(wf_arr), dtype=np.float32)
                x_dst = np.linspace(0.0, 1.0, W, dtype=np.float32)
                wf_w = np.interp(x_dst, x_src, wf_arr).astype(np.float32)
                # Attenuate gently inside the torus center so Lissajous stays clean, bright on flanks
                flank = np.clip((np.abs(self._u[H // 2, :]) - 0.52) / 0.38, 0.18 if vname == "monochrome_scope" else 0.0, 1.0)
                amp_y = self._scale * (0.22 + 0.12 * bass)
                y_trace = cy - wf_w * amp_y
                ys_col = np.arange(H, dtype=np.float32)[:, None]
                d_eq = np.abs(ys_col - y_trace[None, :])
                eq_line = np.exp(-(d_eq / max(0.75, H * 0.011)) ** 2) * flank[None, :]
                img += P["scope"] * (eq_line * (0.72 + 0.35 * energy))[..., None]

        np.clip(img, 0.0, 1.0, out=px)
        return px

    def draw_overlay(self, cv, telem=None) -> None:
        if telem is None or cv.w < 54 or cv.h < 18:
            return
        vname = self.variants[int(getattr(self, "variant", 0)) % len(self.variants)]
        P = _PALETTES[vname]
        fg = tuple(float(c) for c in P["ring"])
        hot = tuple(float(c) for c in P["ring_hot"])
        sub = float(getattr(telem, "sub_env", 0.0))
        hz = float(getattr(telem, "bass_pitch_hz", 55.0))
        cyc = float(getattr(telem, "cycle_phase", 0.0))
        # Subtle corner telemetry ticks well clear of HUD rows
        cv.text(2, 2, f"SUB {int(sub * 100):02d}%  {hz:5.1f}Hz", fg=fg, alpha=0.82)
        tag = f"CYC {cyc:0.2f}"
        cv.text(max(2, cv.w - len(tag) - 2), 2, tag, fg=hot, alpha=0.82)
