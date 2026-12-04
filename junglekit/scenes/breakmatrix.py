# SPDX-License-Identifier: AGPL-3.0-or-later
"""Breakcore Slice Matrix — 3D cyber-tunnel, live breakbeat slicer & glitch scope."""

from __future__ import annotations

import math
import numpy as np

from .base import Scene

# Variant palettes: (void_bg, tunnel_primary, tunnel_secondary, slice_hot, wave_col, shard_col, scanline_amt, p_norm)
_PALETTES = {
    "glitch_core": (
        np.array([0.015, 0.012, 0.038], np.float32),
        np.array([0.08, 0.86, 1.00], np.float32),
        np.array([0.72, 0.14, 0.96], np.float32),
        np.array([1.00, 0.22, 0.68], np.float32),
        np.array([0.35, 1.00, 0.92], np.float32),
        np.array([1.00, 0.78, 0.25], np.float32),
        0.09,
        4.0,
    ),
    "acid_wire": (
        np.array([0.010, 0.024, 0.014], np.float32),
        np.array([0.46, 1.00, 0.16], np.float32),
        np.array([0.08, 0.78, 0.56], np.float32),
        np.array([1.00, 0.92, 0.18], np.float32),
        np.array([0.78, 1.00, 0.30], np.float32),
        np.array([0.85, 0.24, 1.00], np.float32),
        0.10,
        2.6,
    ),
    "crt_overload": (
        np.array([0.026, 0.008, 0.010], np.float32),
        np.array([1.00, 0.34, 0.12], np.float32),
        np.array([0.96, 0.10, 0.36], np.float32),
        np.array([1.00, 0.88, 0.34], np.float32),
        np.array([0.24, 0.96, 1.00], np.float32),
        np.array([1.00, 0.52, 0.18], np.float32),
        0.24,
        6.0,
    ),
}


def _draw_segment(px: np.ndarray, x0: float, y0: float, x1: float, y1: float,
                  color: np.ndarray, thickness: float = 0.85) -> None:
    """Fast bounded anti-aliased additive line segment into px (H, W, 3)."""
    H, W, _ = px.shape
    pad = int(math.ceil(thickness + 1.5))
    bx0 = max(0, int(math.floor(min(x0, x1))) - pad)
    bx1 = min(W, int(math.ceil(max(x0, x1))) + pad + 1)
    by0 = max(0, int(math.floor(min(y0, y1))) - pad)
    by1 = min(H, int(math.ceil(max(y0, y1))) + pad + 1)
    if bx0 >= bx1 or by0 >= by1:
        return
    dx = x1 - x0
    dy = y1 - y0
    len2 = dx * dx + dy * dy + 1e-6
    xs = np.arange(bx0, bx1, dtype=np.float32)[None, :]
    ys = np.arange(by0, by1, dtype=np.float32)[:, None]
    t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / len2, 0.0, 1.0)
    px_d = xs - (x0 + t * dx)
    py_d = ys - (y0 + t * dy)
    d2 = px_d * px_d + py_d * py_d
    w = np.exp(-d2 / (thickness * thickness * 0.72 + 1e-5))
    px[by0:by1, bx0:bx1] += w[..., None] * color


class BreakMatrixScene(Scene):
    key = "breakmatrix"
    title = "Breakcore Slice Matrix"
    subtitle = "3D cyber-tunnel & live breakbeat slicer"
    default_genre = "breakcore"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.14
    gamma = 0.90
    floor = 0.04
    edges = False
    variants = ("glitch_core", "acid_wire", "crt_overload")
    variant_labels = ("Glitch Core", "Acid Wire", "CRT Overload")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not hasattr(self, "rng") or self.rng is None:
            self.rng = np.random.default_rng(1337)
        self._z_travel = 0.0
        self._bank = 0.0
        self._calm = 0.0
        self._strobe = 0.0
        self._prev_kick = 0.0
        self._prev_slice = -1
        self._slice_glow = np.zeros(32, dtype=np.float32)
        # Deterministic procedural mini-waveform profile for up to 32 slices (8 bins each)
        s_rng = np.random.default_rng(909)
        self._slice_wave = np.clip(
            0.22 + 0.78 * (s_rng.random((32, 8), dtype=np.float32) ** 1.3),
            0.15,
            1.0,
        )
        # Emphasize classic break transient peaks on slices 0, 2, 4, 6...
        self._slice_wave[0::4, 0:2] = 0.98
        self._slice_wave[2::4, 1:4] = 0.92
        self._slice_wave[1::2, 3:6] *= 0.85

        # 22 flying 3D wireframe shards: [x, y, z, vx, vy, vz, rot, vrot, size, mix]
        self._n_shards = 22
        self._shards = np.zeros((self._n_shards, 10), dtype=np.float32)
        for i in range(self._n_shards):
            self._reset_shard(i, z=float(self.rng.uniform(0.5, 4.8)))

        self._cache_shape = (0, 0)
        self._u = None
        self._v = None
        self._x_idx = None
        self._scan_mask = None
        self._vignette = None

    def _reset_shard(self, i: int, z: float | None = None) -> None:
        ang = float(self.rng.uniform(0.0, math.tau))
        rad = float(self.rng.uniform(0.32, 1.35))
        self._shards[i] = [
            math.cos(ang) * rad,
            math.sin(ang) * rad,
            z if z is not None else float(self.rng.uniform(3.6, 5.2)),
            math.cos(ang) * float(self.rng.uniform(0.08, 0.38)),
            math.sin(ang) * float(self.rng.uniform(0.08, 0.38)),
            float(self.rng.uniform(1.4, 3.1)),
            float(self.rng.uniform(0.0, math.tau)),
            float(self.rng.uniform(-3.6, 3.6)),
            float(self.rng.uniform(0.10, 0.24)),
            float(self.rng.uniform(0.0, 1.0)),
        ]

    def _ensure_grid(self, H: int, W: int) -> None:
        if self._cache_shape == (H, W):
            return
        self._cache_shape = (H, W)
        ys = np.arange(H, dtype=np.float32) + 0.5
        xs = np.arange(W, dtype=np.float32) + 0.5
        scale = max(1.0, min(W, H) * 0.5)
        self._u = ((xs - W * 0.5) / scale)[None, :]
        self._v = ((ys - H * 0.44) / scale)[:, None]
        self._x_idx = np.arange(W, dtype=np.int32)
        self._scan_mask = ((np.arange(H) & 1) == 0).astype(np.float32)[:, None, None]
        nx = (xs - W * 0.5) / max(1.0, W * 0.5)
        ny = (ys - H * 0.5) / max(1.0, H * 0.5)
        r2 = nx[None, :] ** 2 + ny[:, None] ** 2
        self._vignette = np.clip(1.08 - 0.34 * r2, 0.45, 1.05).astype(np.float32)[..., None]

    def keep_clear(self):
        if self.w >= 48 and self.h >= 18:
            # Keep the lower-center slice matrix readable
            return (int(self.w * 0.08), int(self.h * 0.60), int(self.w * 0.84), int(self.h * 0.28))
        return None

    def update(self, dt: float, telem=None) -> None:
        dt = float(min(max(dt, 0.0), 0.1))
        self.t = getattr(self, "t", 0.0) + dt
        if telem is None:
            return

        is_bd = bool(getattr(telem, "is_breakdown", False))
        target_calm = 1.0 if is_bd else 0.0
        self._calm += (target_calm - self._calm) * min(1.0, dt * 4.5)

        bpm = float(getattr(telem, "bpm", 190.0))
        energy = float(getattr(telem, "energy", 0.5))
        kick = float(getattr(telem, "kick_env", 0.0))
        snare = float(getattr(telem, "snare_env", 0.0))
        chaos = float(getattr(telem, "chaos", 0.0))
        brk_speed = float(getattr(telem, "break_speed", 1.0))
        brk_rev = bool(getattr(telem, "break_reversed", False))
        is_drop = bool(getattr(telem, "is_drop", False))

        # Tunnel travel speed reacts to BPM, break playback speed & direction
        dir_sign = -1.0 if brk_rev else 1.0
        speed_mag = (bpm / 140.0) * (0.45 + 0.65 * abs(brk_speed)) * (0.35 + 0.95 * (1.0 - 0.72 * self._calm))
        self._z_travel += dt * dir_sign * speed_mag * (2.6 + 1.4 * energy + 0.9 * kick)

        # Camera banking
        target_bank = 0.28 * math.sin(self.t * 0.85) + 0.22 * snare * (1.0 - self._calm) * (1.0 if brk_rev else -1.0)
        self._bank += (target_bank - self._bank) * min(1.0, dt * 7.0)

        # Slice glow trails
        self._slice_glow *= math.exp(-5.2 * dt)
        n_slices = max(4, min(32, int(getattr(telem, "break_slice_count", 8) or 8)))
        s_idx = int(getattr(telem, "break_slice_idx", 0)) % n_slices
        if s_idx != self._prev_slice or getattr(telem, "break_env", 0.0) > 0.35:
            self._slice_glow[s_idx] = 1.0
            self._prev_slice = s_idx
        else:
            self._slice_glow[s_idx] = max(float(self._slice_glow[s_idx]), 0.65)

        # Strobe flash on drop transient hits
        if is_drop and not is_bd and kick > 0.72 and self._prev_kick <= 0.72:
            self._strobe = 1.0
        elif is_drop and not is_bd and snare > 0.82 and chaos > 0.55 and self._strobe < 0.2:
            self._strobe = 0.75
        self._strobe *= math.exp(-13.5 * dt)
        self._prev_kick = kick

        # Advance 3D shards
        shard_spd = (0.28 if is_bd else (1.0 + 1.5 * energy + 1.2 * kick + 0.8 * chaos)) * dir_sign
        self._shards[:, 2] -= self._shards[:, 5] * dt * shard_spd
        self._shards[:, 0] += self._shards[:, 3] * dt * (0.25 + 0.75 * (1.0 - self._calm))
        self._shards[:, 1] += self._shards[:, 4] * dt * (0.25 + 0.75 * (1.0 - self._calm))
        self._shards[:, 6] += self._shards[:, 7] * dt * (0.3 + 0.9 * (1.0 - self._calm))

        for i in range(self._n_shards):
            z = float(self._shards[i, 2])
            if z < 0.28:
                self._reset_shard(i, z=float(self.rng.uniform(3.8, 5.2)))
            elif z > 5.6:
                self._reset_shard(i, z=float(self.rng.uniform(0.35, 0.75)))

    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W, _ = px.shape
        if H <= 0 or W <= 0:
            return px
        self._ensure_grid(H, W)

        vname = self.variants[int(getattr(self, "variant", 0)) % len(self.variants)]
        void_bg, c_pri, c_sec, c_hot, c_wave, c_shard, scan_amt, p_norm = _PALETTES[vname]

        kick = float(getattr(telem, "kick_env", 0.0)) if telem else 0.0
        snare = float(getattr(telem, "snare_env", 0.0)) if telem else 0.0
        hat = float(getattr(telem, "hat_env", 0.0)) if telem else 0.0
        sub = float(getattr(telem, "sub_env", 0.0)) if telem else 0.0
        brk_env = float(getattr(telem, "break_env", 0.35)) if telem else 0.35
        energy = float(getattr(telem, "energy", 0.45)) if telem else 0.45
        chaos = float(getattr(telem, "chaos", 0.2)) if telem else 0.2
        flux = float(getattr(telem, "flux", 0.2)) if telem else 0.2
        beat_phase = float(getattr(telem, "beat_phase", 0.0)) if telem else 0.0
        phrase_phase = float(getattr(telem, "phrase_phase", 0.0)) if telem else 0.0
        brk_rev = bool(getattr(telem, "break_reversed", False)) if telem else False
        n_slices = max(4, min(32, int(getattr(telem, "break_slice_count", 8) or 8))) if telem else 8
        s_idx = int(getattr(telem, "break_slice_idx", 0)) % n_slices if telem else 0
        calm = self._calm
        active = 1.0 - calm

        # ------------------------------------------------------------------
        # 1. 3D Perspective Cyber-Tunnel
        # ------------------------------------------------------------------
        cb = math.cos(self._bank)
        sb = math.sin(self._bank)
        # Subtle vanishing point jitter on heavy chaos/snare
        jx = (0.04 * snare + 0.03 * chaos) * active * math.sin(self.t * 37.0)
        jy = (0.03 * kick + 0.02 * chaos) * active * math.cos(self.t * 29.0)
        u0 = self._u + jx
        v0 = self._v + jy
        ur = u0 * cb - v0 * sb
        vr = u0 * sb + v0 * cb

        # Superellipse cross-section morphing subtly with phrase
        p = p_norm + 1.2 * math.sin(phrase_phase * math.tau)
        au = np.abs(ur) + 1e-4
        av = np.abs(vr) + 1e-4
        r_shape = np.power(np.power(au, p) + np.power(av, p), 1.0 / p)
        r_euc = np.hypot(ur, vr) + 1e-4
        ang = np.arctan2(vr, ur)

        # Perspective inverse depth
        z = 1.15 / (r_shape + 0.09)
        z_scroll = z * 2.4 - self._z_travel

        # Depth wireframe rings
        ring_wave = np.abs(np.sin(z_scroll * math.pi))
        ring_sharp = np.power(np.clip(1.0 - ring_wave, 0.0, 1.0), 10.0 if calm > 0.5 else 6.5)

        # Radial struts (12 spokes in active, 8 crisp spokes in breakdown)
        n_spokes = 8.0 if calm > 0.6 else 12.0
        twist = 0.25 * math.sin(self.t * 0.6) * z * active
        spoke_wave = np.abs(np.sin((ang + twist) * (n_spokes * 0.5)))
        spoke_sharp = np.power(np.clip(1.0 - spoke_wave, 0.0, 1.0), 14.0 if calm > 0.5 else 10.0)

        # Running digital data blocks on tunnel walls (subtle, keep rings crisp!)
        cell_z = np.floor(z_scroll * 2.0)
        cell_a = np.floor((ang + math.pi) / math.tau * 24.0)
        cell_hash = np.sin(cell_z * 12.9898 + cell_a * 78.233 + math.floor(self.t * 10.0) * 0.7) * 43758.5453
        cell_bit = (cell_hash - np.floor(cell_hash)) > (0.82 - 0.14 * energy - 0.08 * hat)
        wall_bits = cell_bit.astype(np.float32) * (0.18 * active) * np.clip(1.0 - ring_sharp, 0.0, 1.0)

        # Fog & core portal glow
        fog = np.clip(r_shape * 1.25, 0.0, 1.0) * np.exp(-0.12 * np.maximum(z - 1.2, 0.0))
        core_glow = np.exp(-r_euc * (4.8 - 1.4 * sub - 1.1 * kick)) * (0.45 + 0.55 * sub + 0.45 * kick)

        # Pulse ring wave radiating outward on kick
        kick_ring_r = 0.14 + beat_phase * 1.45
        kick_ring = np.exp(-((r_shape - kick_ring_r) / 0.055) ** 2) * (0.72 * kick + 0.35 * snare) * active

        # Compose tunnel RGB
        wire_mix = np.clip(0.5 + 0.5 * np.sin(z * 0.9 - self.t * 1.8), 0.0, 1.0)
        wire_col = c_pri * (1.0 - wire_mix[..., None]) + c_sec * wire_mix[..., None]
        if brk_rev:
            wire_col = wire_col * 0.68 + c_hot * 0.42

        ring_gain = (0.78 + 0.55 * kick + 0.38 * energy) * (1.0 - 0.28 * calm)
        spoke_gain = (0.62 + 0.35 * hat) * (1.0 - 0.22 * calm)

        img = np.empty((H, W, 3), dtype=np.float32)
        img[:] = void_bg
        img += wire_col * ((ring_sharp * ring_gain + spoke_sharp * spoke_gain) * fog)[..., None]
        img += c_sec * (wall_bits * fog * (0.7 + 0.5 * brk_env))[..., None]
        img += (c_pri * 0.45 + c_hot * 0.55) * (core_glow * (0.55 + 0.45 * active))[..., None]
        img += c_hot * (kick_ring * np.clip(fog + 0.25, 0.0, 1.0))[..., None]

        # ------------------------------------------------------------------
        # 2. Flying 3D Wireframe Shards (muted to quiet dust in breakdown)
        # ------------------------------------------------------------------
        if H >= 16 and W >= 24 and active > 0.15:
            scale = min(W, H) * 0.52
            cx, cy = W * 0.5, H * 0.44
            for i in range(self._n_shards):
                sx, sy, sz, _, _, _, srot, _, ssize, smix = self._shards[i]
                if sz <= 0.32 or sz > 4.9:
                    continue
                inv_z = 1.0 / sz
                depth_fade = float(np.clip((4.8 - sz) / 3.8, 0.0, 1.0) * np.clip((sz - 0.32) / 0.55, 0.0, 1.0))
                if depth_fade < 0.05:
                    continue
                px_c = cx + sx * inv_z * scale
                py_c = cy + sy * inv_z * scale
                rad_px = ssize * inv_z * scale
                if rad_px < 1.2 or px_c < -rad_px or px_c > W + rad_px or py_c < -rad_px or py_c > H + rad_px:
                    continue
                pts = []
                for k in range(3):
                    a = srot + k * (math.tau / 3.0) + (0.35 if k == 2 else 0.0)
                    r_k = rad_px * (1.35 if k == 0 else 0.85)
                    pts.append((px_c + math.cos(a) * r_k, py_c + math.sin(a) * r_k))
                scol = (c_shard * smix + c_pri * (1.0 - smix)) * (depth_fade * active * (0.72 + 0.52 * snare + 0.32 * kick))
                _draw_segment(img, pts[0][0], pts[0][1], pts[1][0], pts[1][1], scol, 0.72)
                _draw_segment(img, pts[1][0], pts[1][1], pts[2][0], pts[2][1], scol, 0.72)
                _draw_segment(img, pts[2][0], pts[2][1], pts[0][0], pts[0][1], scol, 0.72)

        # ------------------------------------------------------------------
        # 3. Live Waveform Trace (telem.waveform) across upper-center
        # ------------------------------------------------------------------
        if telem is not None and H >= 12 and W >= 16:
            wf = getattr(telem, "waveform", None)
            if wf is not None and len(wf) >= 2:
                wf_arr = np.asarray(wf, dtype=np.float32)
                x_src = np.linspace(0.0, 1.0, len(wf_arr), dtype=np.float32)
                x_dst = np.linspace(0.0, 1.0, W, dtype=np.float32)
                samples = np.interp(x_dst, x_src, wf_arr).astype(np.float32)
                y_mid = H * 0.28
                amp = H * (0.085 + 0.085 * brk_env + 0.045 * energy) * (0.45 + 0.55 * active)
                y_curve = y_mid - samples * amp
                ys_col = np.arange(H, dtype=np.float32)[:, None]
                dist = np.abs(ys_col - y_curve[None, :])
                core = np.exp(-(dist / max(0.75, H * 0.011)) ** 2)
                halo = np.exp(-(dist / max(1.9, H * 0.032)) ** 2) * 0.38
                edge_env = np.maximum(0.0, np.sin(np.linspace(0.0, math.pi, W, dtype=np.float32)))[None, :] ** 0.35
                w_gain = (0.80 + 0.52 * brk_env + 0.32 * snare) * edge_env
                img += (c_wave * 0.78 + np.array([0.22, 0.22, 0.22], np.float32)) * (core * w_gain)[..., None]
                img += c_pri * (halo * w_gain)[..., None]
                if chaos > 0.50 and active > 0.3:
                    echo_shift = max(1, W // 30)
                    y_echo = y_mid - np.roll(samples, echo_shift) * (amp * 0.72) + H * 0.018
                    d_echo = np.abs(ys_col - y_echo[None, :])
                    echo = np.exp(-(d_echo / max(0.85, H * 0.013)) ** 2) * (chaos * 0.60 * active) * edge_env
                    img += c_hot * echo[..., None]

        # ------------------------------------------------------------------
        # 4. Glitch Tearing & RGB Chromatic Aberration on 3D Backdrop
        #    (applied BEFORE slice matrix so the slicer stays crisp & legible!)
        # ------------------------------------------------------------------
        glitch_lvl = (0.64 * chaos + 0.48 * flux + 0.45 * snare) * active

        # tears on the snares of an edited break, colour fringes on most of a busy one
        if glitch_lvl > 0.60 and H >= 16 and W >= 24:
            n_tears = min(6, 1 + int(glitch_lvl * 4.5))
            seed_step = int(self.t * 24.0)
            max_shift = max(1, int(W * 0.075 * min(1.2, glitch_lvl)))
            for k in range(n_tears):
                h_val = math.sin(seed_step * 19.31 + k * 71.73) * 43758.5453
                hf = h_val - math.floor(h_val)
                y0 = int(hf * (H - 3))
                band_h = 1 + int((math.sin(seed_step * 7.1 + k * 31.4) * 0.5 + 0.5) * max(1, H // 20))
                y1 = min(H, y0 + band_h)
                s_val = math.sin(seed_step * 41.9 + k * 17.3)
                shift = int(round(s_val * max_shift))
                if shift != 0:
                    img[y0:y1] = img[y0:y1, (self._x_idx + shift) % W]

        if glitch_lvl > 0.45 and W >= 20:
            ca = min(2, max(1, int(round(glitch_lvl * 1.65))))
            r_chan = np.roll(img[..., 0], -ca, axis=1)
            b_chan = np.roll(img[..., 2], ca, axis=1)
            mix_ca = min(0.62, 0.28 + 0.34 * glitch_lvl)
            img[..., 0] = img[..., 0] * (1.0 - mix_ca) + r_chan * mix_ca
            img[..., 2] = img[..., 2] * (1.0 - mix_ca) + b_chan * mix_ca

        # ------------------------------------------------------------------
        # 5. Live Breakbeat Slice-Grid Panel (crisp holographic HUD plate)
        # ------------------------------------------------------------------
        gy0 = int(H * 0.61)
        gy1 = int(H * 0.87)
        gx0 = int(W * 0.07)
        gx1 = int(W * 0.93)
        gw = gx1 - gx0
        gh = gy1 - gy0
        if gw >= max(12, n_slices * 2) and gh >= 6:
            # Translucent dark plate so slices pop with razor contrast
            img[gy0:gy1, gx0:gx1] *= (0.20 + 0.12 * calm)

            # Outer glowing frame of the slice bank
            frame_col = c_pri * (0.72 + 0.32 * kick) * (0.58 + 0.42 * active)
            img[gy0, gx0:gx1] = np.maximum(img[gy0, gx0:gx1], frame_col)
            img[gy1 - 1, gx0:gx1] = np.maximum(img[gy1 - 1, gx0:gx1], frame_col)
            img[gy0:gy1, gx0] = np.maximum(img[gy0:gy1, gx0], frame_col)
            img[gy0:gy1, gx1 - 1] = np.maximum(img[gy0:gy1, gx1 - 1], frame_col)

            inner_y0 = gy0 + 1
            inner_y1 = gy1 - 1
            ih = max(1, inner_y1 - inner_y0)
            y_mid_grid = (inner_y0 + inner_y1) * 0.5
            ys_g = np.arange(inner_y0, inner_y1, dtype=np.float32)[:, None]

            for i in range(n_slices):
                sx0 = gx0 + 1 + int(round(i * (gw - 2) / n_slices))
                sx1 = gx0 + 1 + int(round((i + 1) * (gw - 2) / n_slices))
                if sx1 - sx0 > 2:
                    sx1 -= 1  # clean 1px separator between slice cells
                if sx1 <= sx0:
                    continue

                is_active = (i == s_idx)
                glow = float(self._slice_glow[i])
                cell_w = sx1 - sx0

                if is_active:
                    hot_col = (c_hot * 0.72 + np.array([0.36, 0.36, 0.36], np.float32)) if not brk_rev else (
                        c_sec * 0.55 + c_hot * 0.55 + np.array([0.28, 0.28, 0.32], np.float32)
                    )
                    base_fill = hot_col * (0.55 + 0.38 * brk_env + 0.22 * kick) * (0.48 + 0.52 * active)
                    img[inner_y0:inner_y1, sx0:sx1] += base_fill
                    img[inner_y0, sx0:sx1] += hot_col * 0.65
                    img[inner_y1 - 1, sx0:sx1] += hot_col * 0.65
                elif glow > 0.04:
                    trail_col = c_sec * 0.55 + c_hot * 0.45
                    img[inner_y0:inner_y1, sx0:sx1] += trail_col * (glow * 0.46 * (0.45 + 0.55 * active))
                else:
                    img[inner_y0:inner_y1, sx0:sx1] += c_pri * 0.08

                w_bins = self._slice_wave[i % 32]
                col_pos = np.linspace(0.0, len(w_bins) - 1, cell_w, dtype=np.float32)
                bin_idx = np.clip(col_pos.astype(np.int32), 0, len(w_bins) - 1)
                amp_slice = w_bins[bin_idx] * (ih * 0.42)
                in_wave = np.abs(ys_g - y_mid_grid) <= amp_slice[None, :]
                wave_tint = (
                    np.array([1.0, 0.98, 0.96], np.float32)
                    if is_active
                    else (c_wave * (0.42 + 0.58 * glow))
                )
                img[inner_y0:inner_y1, sx0:sx1] += in_wave[..., None].astype(np.float32) * wave_tint * (
                    0.82 if is_active else 0.46
                )

                if is_active and cell_w >= 2:
                    frac = (1.0 - beat_phase) if brk_rev else beat_phase
                    head_x = sx0 + int(np.clip(frac * cell_w, 0, cell_w - 1))
                    img[inner_y0:inner_y1, head_x] = np.array([1.0, 1.0, 1.0], np.float32)

        # ------------------------------------------------------------------
        # 6. Drop Strobe Inversions & CRT Scanlines
        # ------------------------------------------------------------------
        if self._strobe > 0.08:
            st = min(1.0, self._strobe)
            inv = 1.0 - np.clip(img, 0.0, 1.0)
            img = img * (1.0 - 0.62 * st) + inv * (0.62 * st)
            img += np.array([0.22, 0.24, 0.28], np.float32) * (st * 0.55)

        if scan_amt > 0.0:
            img *= 1.0 - scan_amt * self._scan_mask
        img *= self._vignette

        np.clip(img, 0.0, 1.0, out=px)
        return px

    def draw_overlay(self, cv, telem=None) -> None:
        if telem is None or cv.w < 46 or cv.h < 18:
            return
        vname = self.variants[int(getattr(self, "variant", 0)) % len(self.variants)]
        _, c_pri, _, c_hot, c_wave, _, _, _ = _PALETTES[vname]
        n_slices = max(4, min(32, int(getattr(telem, "break_slice_count", 8) or 8)))
        s_idx = int(getattr(telem, "break_slice_idx", 0)) % n_slices
        brk_rev = bool(getattr(telem, "break_reversed", False))
        brk_spd = float(getattr(telem, "break_speed", 1.0))
        is_bd = bool(getattr(telem, "is_breakdown", False))
        chaos = float(getattr(telem, "chaos", 0.0))

        # Place crisp technical status strip immediately above the slice grid
        y_row = max(2, min(cv.h - 4, int(cv.h * 0.61) - 1))
        x_left = max(2, int(cv.w * 0.07))
        tag_mode = "DRIFT // WIREFRAME" if is_bd else ("REV << SLICER" if brk_rev else "FWD >> SLICER")
        label = f"[{tag_mode}]  SLICE {s_idx + 1:02d}/{n_slices:02d}  SPD {brk_spd:+.2f}x  CHAOS {int(chaos * 100):02d}%"
        if x_left + len(label) < cv.w - 2:
            col = tuple(float(v) for v in (c_hot if brk_rev else (c_wave if is_bd else c_pri)))
            cv.text(x_left, y_row, label, fg=col, alpha=0.92)
