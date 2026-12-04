# SPDX-License-Identifier: AGPL-3.0-or-later
"""Midnight Highway Weave — high-speed 3D curving expressway & JDM traffic weave.

Renders a true-perspective curving 4-lane midnight expressway with overhead
steel gantries, cowbell-reactive streetlights, nocturnal city skyline, smart
non-colliding traffic overtaking, a sculpted hero JDM sports car with rear wing,
twin tail-light ribbons, exhaust flame pops, tire sparks, FOV speed warp, and a
crisp ASCII cockpit/drift telemetry HUD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from .base import Scene


def _hex(s: str) -> np.ndarray:
    s = s.lstrip("#")
    return np.array(
        [int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0],
        dtype=np.float32,
    )


def _aa(dist: np.ndarray, px_scale: float) -> np.ndarray:
    return np.clip(0.5 - dist / max(px_scale, 1e-4), 0.0, 1.0).astype(np.float32)


def _blend(dst: np.ndarray, col: np.ndarray, alpha: np.ndarray) -> None:
    a = alpha[..., None]
    dst *= (1.0 - a)
    dst += col * a


def _sd_box(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    rad: float = 0.0,
) -> np.ndarray:
    qx = np.abs(x - cx) - (hx - rad)
    qy = np.abs(y - cy) - (hy - rad)
    out = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inn = np.minimum(np.maximum(qx, qy), 0.0)
    return out + inn - rad


def _sd_capsule(
    x: np.ndarray,
    y: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    r: float,
) -> np.ndarray:
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy + 1e-8
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / denom, 0.0, 1.0)
    return np.hypot(x - (ax + dx * t), y - (ay + dy * t)) - r


_LANES = (-1.5, -0.5, 0.5, 1.5)
_PARTIAL = " ▏▎▍▌▋▊▉█"

_VARIANTS = {
    "wangan": {
        "sky_top": _hex("#030612"),
        "sky_mid": _hex("#0a1430"),
        "sky_hor": _hex("#20305a"),
        "moon": _hex("#e8f0ff"),
        "moon_halo": _hex("#4672c4"),
        "city": _hex("#070b18"),
        "city_win": _hex("#ffca6b"),
        "city_win2": _hex("#5cd8ff"),
        "asphalt": _hex("#0b0d14"),
        "asphalt_alt": _hex("#0f121c"),
        "lane_line": _hex("#f2e6c9"),
        "edge_line": _hex("#ffaa33"),
        "guardrail": _hex("#222a3a"),
        "lamp": _hex("#ffaa38"),
        "lamp_cowbell": _hex("#ffe89e"),
        "sign_bg": _hex("#0b5c42"),
        "sign_neon": _hex("#42ffba"),
        "hero_body": _hex("#1c478f"),
        "hero_hi": _hex("#5da4ff"),
        "hero_underglow": _hex("#22d4ff"),
        "tail": _hex("#ff1e38"),
        "hud": (0.36, 0.94, 1.0),
        "hud_warn": (1.0, 0.42, 0.30),
    },
    "memphis": {
        "sky_top": _hex("#090210"),
        "sky_mid": _hex("#220726"),
        "sky_hor": _hex("#590d2e"),
        "moon": _hex("#ff3352"),
        "moon_halo": _hex("#b81448"),
        "city": _hex("#0c0412"),
        "city_win": _hex("#ff4578"),
        "city_win2": _hex("#c66bff"),
        "asphalt": _hex("#0d0812"),
        "asphalt_alt": _hex("#130b1c"),
        "lane_line": _hex("#e8b8ff"),
        "edge_line": _hex("#ff2a6d"),
        "guardrail": _hex("#281430"),
        "lamp": _hex("#cc52ff"),
        "lamp_cowbell": _hex("#ff3878"),
        "sign_bg": _hex("#3d0b3a"),
        "sign_neon": _hex("#ff4298"),
        "hero_body": _hex("#231533"),
        "hero_hi": _hex("#b864ff"),
        "hero_underglow": _hex("#ff2068"),
        "tail": _hex("#ff1430"),
        "hud": (1.0, 0.34, 0.62),
        "hud_warn": (1.0, 0.82, 0.25),
    },
    "outrun": {
        "sky_top": _hex("#08041c"),
        "sky_mid": _hex("#240c4a"),
        "sky_hor": _hex("#b8297a"),
        "moon": _hex("#ffae33"),
        "moon_halo": _hex("#ff3385"),
        "city": _hex("#0b0520"),
        "city_win": _hex("#38f2ff"),
        "city_win2": _hex("#ff5cd6"),
        "asphalt": _hex("#0c071c"),
        "asphalt_alt": _hex("#130b2b"),
        "lane_line": _hex("#38f2ff"),
        "edge_line": _hex("#ff44cc"),
        "guardrail": _hex("#29174a"),
        "lamp": _hex("#38f2ff"),
        "lamp_cowbell": _hex("#ff66dd"),
        "sign_bg": _hex("#162152"),
        "sign_neon": _hex("#38f2ff"),
        "hero_body": _hex("#d6e4f7"),
        "hero_hi": _hex("#ffffff"),
        "hero_underglow": _hex("#ff3ec8"),
        "tail": _hex("#ff2658"),
        "hud": (0.28, 0.96, 1.0),
        "hud_warn": (1.0, 0.36, 0.78),
    },
}

_TRAFFIC_COLORS = (
    _hex("#3a1b24"),
    _hex("#222b38"),
    _hex("#1a302d"),
    _hex("#382b1c"),
    _hex("#2c223b"),
    _hex("#363a42"),
)


@dataclass
class _TrafficCar:
    lane: int
    x: float
    z: float
    speed: float
    color_idx: int
    width: float
    height: float
    passed: bool = False


class HighwayScene(Scene):
    key = "highway"
    title = "Midnight Highway Weave"
    subtitle = "High-speed midnight expressway drift & traffic weave"
    default_genre = "phonk"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.14
    gamma = 0.88
    floor = 0.04
    edges = False
    variants = ("wangan", "memphis", "outrun")
    variant_labels = ("Wangan", "Memphis", "Outrun")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._grid_shape: tuple[int, int] = (0, 0)
        self._xn: np.ndarray | None = None
        self._yn: np.ndarray | None = None
        self._aspect: float = 1.6

        # Highway & vehicle physics state
        self._dist: float = 0.0
        self._speed: float = 52.0       # world units / sec (~240 KM/H)
        self._curve: float = 0.0
        self._hill: float = 0.0
        self._hero_lane: int = 1
        self._hero_x: float = _LANES[1]
        self._hero_vx: float = 0.0
        self._cam_x: float = _LANES[1] * 0.70
        self._weave_cd: float = 0.0
        self._energy_bar: float = 0.0   # energy averaged over about a bar: drop-like passages, not single kicks
        self._near_miss: float = 0.0
        self._exhaust_pop: float = 0.0
        self._cowbell_flash: float = 0.0
        self._fov_warp: float = 0.0
        self._kick_jolt: float = 0.0

        # Deterministic traffic & skyline data
        self._rng = np.random.default_rng(808)
        self._traffic: list[_TrafficCar] = []
        self._init_traffic()

        # Pre-generated city skyline profile (128 columns across horizon)
        n_sky = 128
        sky_rng = np.random.default_rng(1337)
        self._sky_h = sky_rng.uniform(0.05, 0.27, n_sky).astype(np.float32)
        # Add 3 iconic taller skyscrapers
        for idx, bh in ((24, 0.36), (62, 0.42), (96, 0.34)):
            self._sky_h[idx - 1 : idx + 2] = bh
        self._sky_win_seed = sky_rng.uniform(0.0, 1.0, (n_sky, 24)).astype(np.float32)

        # Deterministic rain/speed streak seeds
        self._rain_x = sky_rng.uniform(-1.9, 1.9, 34).astype(np.float32)
        self._rain_y = sky_rng.uniform(-1.0, 0.25, 34).astype(np.float32)
        self._rain_spd = sky_rng.uniform(1.6, 3.2, 34).astype(np.float32)

    def _init_traffic(self) -> None:
        self._traffic.clear()
        # 10 staggered cars across 4 lanes so mid-ground overtaking is always lively
        z_slots = (11.0, 18.0, 25.0, 32.0, 40.0, 48.0, 56.0, 64.0, 73.0, 82.0)
        lanes = (2, 0, 3, 1, 0, 2, 3, 1, 2, 0)
        for i, (z0, ln) in enumerate(zip(z_slots, lanes)):
            self._traffic.append(
                _TrafficCar(
                    lane=ln,
                    x=_LANES[ln],
                    z=z0,
                    speed=float(self._rng.uniform(23.0, 35.0)),
                    color_idx=i % len(_TRAFFIC_COLORS),
                    width=float(self._rng.uniform(0.72, 0.82)),
                    height=float(self._rng.uniform(0.60, 0.72)),
                )
            )

    def _ensure_grid(self, H: int, W: int) -> tuple[np.ndarray, np.ndarray, float]:
        if self._grid_shape != (H, W):
            self._grid_shape = (H, W)
            aspect = float(W) / max(float(H), 1.0)
            self._aspect = aspect
            ys = np.linspace(-1.0, 1.0, H, dtype=np.float32)
            xs = np.linspace(-aspect, aspect, W, dtype=np.float32)
            self._yn, self._xn = np.meshgrid(ys, xs, indexing="ij")
        return self._xn, self._yn, self._aspect

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 30 or self.h < 14:
            return None
        # Keep the hero JDM sports car & immediate highway center clear
        cx0 = int(self.w * 0.30)
        cy0 = int(self.h * 0.62)
        return (cx0, cy0, max(14, int(self.w * 0.40)), max(5, int(self.h * 0.32)))

    def _pick_weave_lane(self, hero_z: float, aggressive: bool) -> int:
        best_lane = self._hero_lane
        best_score = -1e9
        for ln in range(4):
            lx = _LANES[ln]
            min_ahead = 120.0
            blocked_side = False
            for car in self._traffic:
                if abs(car.x - lx) < 0.72:
                    dz = car.z - hero_z
                    if -3.0 <= dz <= 10.5:
                        blocked_side = True
                        break
                    if dz > 0.0:
                        min_ahead = min(min_ahead, dz)
            if blocked_side:
                continue
            # Also make sure intermediate lanes on multi-lane crossing aren't blocked right beside us
            step = 1 if ln > self._hero_lane else -1
            path_clear = True
            for mid_ln in range(self._hero_lane + step, ln, step):
                mx = _LANES[mid_ln]
                for car in self._traffic:
                    if abs(car.x - mx) < 0.72 and -2.5 <= (car.z - hero_z) <= 11.5:
                        path_clear = False
                        break
                if not path_clear:
                    break
            if not path_clear:
                continue

            # Score lane: prioritize open road ahead, slight preference for adjacent lane weaves
            dist_pen = abs(ln - self._hero_lane) * (3.5 if aggressive else 7.0)
            center_bonus = 2.0 if ln in (1, 2) else 0.0
            score = min(min_ahead, 65.0) - dist_pen + center_bonus
            # On aggressive weaves, reward changing lane if clear ahead
            if aggressive and ln != self._hero_lane and min_ahead > 24.0:
                score += 6.5
            if score > best_score:
                best_score = score
                best_lane = ln
        return best_lane

    def update(self, dt: float, telem=None) -> None:
        dt = max(0.0, min(float(dt), 0.1))
        self.t += dt

        kick_env = float(getattr(telem, "kick_env", 0.25)) if telem else 0.25
        snare_env = float(getattr(telem, "snare_env", 0.15)) if telem else 0.15
        sub_env = float(getattr(telem, "sub_env", 0.30)) if telem else 0.30
        bass_env = float(getattr(telem, "bass_env", 0.30)) if telem else 0.30
        lead_env = float(getattr(telem, "lead_env", 0.20)) if telem else 0.20
        energy = float(getattr(telem, "energy", 0.50)) if telem else 0.50
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        is_breakdown = bool(getattr(telem, "is_breakdown", False)) if telem else False

        # Dynamic highway speed (surges on drops and sub hits, cruises smoothly in breakdown)
        target_spd = (38.0 if is_breakdown else 50.0) + 18.0 * energy + 10.0 * sub_env + (12.0 if is_drop else 0.0)
        self._speed += (target_spd - self._speed) * min(1.0, dt * 4.5)
        self._dist += self._speed * dt

        # Smooth sweeping highway S-curves & subtle vertical highway cresting
        self._curve = (
            0.85 * math.sin(self.t * 0.34)
            + 0.45 * math.sin(self.t * 0.77 + 1.4)
            + 0.20 * math.cos(self.t * 0.19)
        )
        self._hill = 0.032 * math.sin(self.t * 0.48 + 0.5)

        # Reactive flashes & camera dynamics
        self._cowbell_flash = max(self._cowbell_flash * math.exp(-dt * 11.0), lead_env)
        self._fov_warp += ((sub_env * 0.65 + bass_env * 0.45 + (0.25 if is_drop else 0.0)) - self._fov_warp) * min(1.0, dt * 10.0)
        self._exhaust_pop = max(self._exhaust_pop * math.exp(-dt * 13.0), max(kick_env * 0.95, sub_env * 0.80, snare_env * 0.55))
        self._kick_jolt = max(self._kick_jolt * math.exp(-dt * 16.0), kick_env)
        self._near_miss = max(0.0, self._near_miss - dt * 1.4)

        # Update traffic cars and enforce safe respawning
        hero_z = 3.9
        for car in self._traffic:
            rel_v = self._speed - car.speed
            # Safety speed guard if hero ever somehow gets right behind a car while changing lanes
            if abs(car.x - self._hero_x) < 0.68 and hero_z < car.z < hero_z + 7.0:
                rel_v = min(rel_v, 2.0)
            car.z -= rel_v * dt

            # Detect thrilling close-cut overtake!
            if not car.passed and car.z < hero_z + 0.6:
                car.passed = True
                if 0.65 <= abs(car.x - self._hero_x) <= 1.45:
                    self._near_miss = 1.0

            if car.z < 1.0:
                # Respawn smoothly in active mid-far zone without creating a 4-lane wall
                best_z = 74.0 + float(self._rng.uniform(0.0, 20.0))
                cand_lanes = list(range(4))
                self._rng.shuffle(cand_lanes)
                chosen = cand_lanes[0]
                for ln in cand_lanes:
                    lx = _LANES[ln]
                    too_close = any(
                        other is not car and abs(other.x - lx) < 0.5 and abs(other.z - best_z) < 15.0
                        for other in self._traffic
                    )
                    band_count = sum(1 for other in self._traffic if other is not car and abs(other.z - best_z) < 11.0)
                    if not too_close and band_count < 2:
                        chosen = ln
                        break
                car.lane = chosen
                car.x = _LANES[chosen]
                car.z = best_z
                car.speed = float(self._rng.uniform(23.0, 35.0))
                car.color_idx = int(self._rng.integers(0, len(_TRAFFIC_COLORS)))
                car.passed = False

        # Smart non-colliding lane weave controller
        self._weave_cd = max(0.0, self._weave_cd - dt)
        cur_lx = _LANES[self._hero_lane]
        ahead_in_lane = min(
            (c.z - hero_z for c in self._traffic if abs(c.x - cur_lx) < 0.72 and c.z > hero_z - 1.0),
            default=120.0,
        )
        need_evade = ahead_in_lane < 26.0
        self._energy_bar += (energy - self._energy_bar) * min(1.0, dt / 1.4)
        want_style = self._weave_cd <= 0.0 and (is_drop or self._energy_bar > 0.60)
        if need_evade or want_style:
            new_lane = self._pick_weave_lane(hero_z, aggressive=not need_evade)
            if new_lane != self._hero_lane:
                self._hero_lane = new_lane
                self._weave_cd = 0.55 if is_drop else 1.05

        # Spring-damper lateral motion for silky JDM weave & body roll!
        target_x = _LANES[self._hero_lane]
        acc = (target_x - self._hero_x) * 32.0 - self._hero_vx * 8.2
        self._hero_vx += acc * dt
        self._hero_x = max(-1.62, min(1.62, self._hero_x + self._hero_vx * dt))

        # Final strict non-overlap safety separation against any car right at hero_z
        for car in self._traffic:
            if abs(car.z - hero_z) < 2.2 and abs(car.x - self._hero_x) < 0.78:
                push_dir = 1.0 if self._hero_x >= car.x else -1.0
                self._hero_x = max(-1.62, min(1.62, car.x + push_dir * 0.82))

        # Chase camera smoothly tracks hero car
        cam_target = self._hero_x * 0.68
        self._cam_x += (cam_target - self._cam_x) * min(1.0, dt * 6.5)

    def _variant_palette(self) -> dict:
        name = self.variants[self.variant % len(self.variants)]
        return _VARIANTS.get(name, _VARIANTS["wangan"])

    def _bend(self, z: np.ndarray | float) -> np.ndarray | float:
        return self._curve * (z * z) * 0.00145

    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W = px.shape[0], px.shape[1]
        if H <= 0 or W <= 0:
            return px
        xn, yn, aspect = self._ensure_grid(H, W)
        px_scale = 2.2 / max(float(H), 1.0)
        pal = self._variant_palette()
        vname = self.variants[self.variant % len(self.variants)]

        hat_env = float(getattr(telem, "hat_env", 0.25)) if telem else 0.25
        sub_env = float(getattr(telem, "sub_env", 0.30)) if telem else 0.30
        kick_env = float(getattr(telem, "kick_env", 0.25)) if telem else 0.25
        energy = float(getattr(telem, "energy", 0.50)) if telem else 0.50
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False

        horizon_y = -0.15 + self._hill
        cam_h = 1.65 - 0.14 * self._fov_warp
        focal = 1.50 / (1.0 + 0.16 * self._fov_warp)
        x_vanish = self._curve * 0.14
        cowbell = self._cowbell_flash

        # ------------------------------------------------------------------
        # 1. Nocturnal Sky, Atmospheric Moon/Sun & Distant City Skyline
        # ------------------------------------------------------------------
        sky_t = np.clip((yn + 1.0) / max(horizon_y + 1.0, 0.15), 0.0, 1.0)
        t_lo = np.clip(sky_t * 2.0, 0.0, 1.0)[..., None]
        t_hi = np.clip((sky_t - 0.5) * 2.0, 0.0, 1.0)[..., None]
        sky_col = np.where(
            sky_t[..., None] < 0.5,
            pal["sky_top"] * (1.0 - t_lo) + pal["sky_mid"] * t_lo,
            pal["sky_mid"] * (1.0 - t_hi) + pal["sky_hor"] * t_hi,
        )
        px[:] = sky_col

        # Horizon cowbell/energy atmospheric surge
        hor_glow = np.exp(-((yn - horizon_y) / 0.18) ** 2) * (0.20 + 0.35 * cowbell + 0.20 * energy)
        px += pal["lamp"] * (hor_glow * 0.35)[..., None]

        # Moon (or striped synthwave sun in outrun!)
        moon_x = -0.58 * min(aspect, 1.6) / 1.6 + x_vanish * 0.4
        moon_y = horizon_y - 0.34
        moon_r = 0.20 if vname == "outrun" else 0.13
        d_moon = np.hypot(xn - moon_x, yn - moon_y)
        # Soft halo
        px += pal["moon_halo"] * (np.exp(-(d_moon / (moon_r * 2.6)) ** 2) * (0.45 + 0.25 * cowbell))[..., None]
        moon_a = _aa(d_moon - moon_r, px_scale) * (yn < horizon_y + 0.02)
        if vname == "outrun":
            # Iconic Outrun horizontal sun stripes near lower half
            stripe = np.where(yn > moon_y + 0.01, (np.sin((yn - moon_y) * 95.0) > -0.25).astype(np.float32), 1.0)
            m_grad = np.clip((yn - (moon_y - moon_r)) / max(2.0 * moon_r, 1e-4), 0.0, 1.0)[..., None]
            m_col = _hex("#ffe866") * (1.0 - m_grad) + _hex("#ff2a85") * m_grad
            _blend(px, m_col, moon_a * stripe)
        else:
            _blend(px, pal["moon"], moon_a * 0.92)

        # Drifting atmospheric night clouds
        cloud_y = yn - (horizon_y - 0.38)
        cloud_band = np.exp(-((cloud_y / 0.22) ** 2)) * (yn < horizon_y)
        c_wave = (
            np.sin((xn - x_vanish * 0.6) * 3.8 + self.t * 0.25)
            * np.cos((xn + yn * 2.2) * 5.2 - self.t * 0.18)
        )
        cloud_a = np.clip(c_wave * 0.5 + 0.35, 0.0, 1.0) * cloud_band * 0.22
        px += pal["moon_halo"] * cloud_a[..., None]

        # Distant City Skyline Silhouettes + Twinkling Window Grids
        sky_rows = yn < horizon_y + 0.01
        if np.any(sky_rows):
            n_sky = len(self._sky_h)
            u_sky = ((xn - x_vanish * 0.55) / max(2.0 * aspect, 1.0) + 0.5) * n_sky
            b_idx = np.mod(np.floor(u_sky).astype(np.int32), n_sky)
            b_frac = u_sky - np.floor(u_sky)
            b_top = horizon_y - self._sky_h[b_idx]
            in_bldg = sky_rows & (yn >= b_top) & (b_frac > 0.06) & (b_frac < 0.94)
            _blend(px, pal["city"], in_bldg.astype(np.float32))

            # Illuminated skyscraper windows
            wy = np.clip(((yn - b_top) / 0.024).astype(np.int32), 0, 23)
            wx_ok = ((b_frac * 5.0) % 1.0) > 0.36
            wy_ok = (((yn - b_top) / 0.024) % 1.0) > 0.38
            win_val = self._sky_win_seed[b_idx, wy]
            lit1 = in_bldg & wx_ok & wy_ok & (win_val > 0.72)
            lit2 = in_bldg & wx_ok & wy_ok & (win_val < 0.14)
            twinkle = 0.72 + 0.35 * cowbell
            px += pal["city_win"] * (lit1.astype(np.float32) * 0.68 * twinkle)[..., None]
            px += pal["city_win2"] * (lit2.astype(np.float32) * 0.72 * twinkle)[..., None]

        # ------------------------------------------------------------------
        # 2. Vectorized 3D Curving 4-Lane Expressway Surface
        # ------------------------------------------------------------------
        road_rows = yn > horizon_y + 0.002
        dy = np.maximum(yn - horizon_y, 0.004)
        z_road = cam_h / dy  # world depth at each pixel row
        bend_road = self._bend(z_road)
        # Road-space lateral coordinate u in lane units (road width = [-2.0, +2.0])
        u_road = (xn - x_vanish) * (z_road / focal) + self._cam_x - bend_road
        abs_u = np.abs(u_road)

        # Fog attenuation with distance
        fog = np.exp(-z_road * 0.024)

        # Ground/void outside expressway deck
        out_deck = road_rows & (abs_u > 2.58)
        out_col = pal["city"] * (0.4 + 0.6 * fog)[..., None]
        if vname == "outrun":
            # Crisp continuous Outrun synthwave horizon grid outside highway edges!
            gz = np.abs(((z_road + self._dist) * 0.16) % 1.0 - 0.5)
            gu = np.abs((abs_u * 0.65) % 1.0 - 0.5)
            gz_line = np.exp(-((gz / (0.045 + 0.0025 * z_road)) ** 2))
            gu_line = np.exp(-((gu / (0.055 + 0.0018 * z_road)) ** 2))
            ogrid = np.maximum(gz_line, gu_line) * out_deck
            out_col = out_col + pal["edge_line"] * (ogrid * fog * 0.52)[..., None]
        _blend(px, out_col, out_deck.astype(np.float32))

        # Concrete expressway barrier walls (|u| in [2.24, 2.58])
        on_wall = road_rows & (abs_u >= 2.24) & (abs_u <= 2.58)
        if np.any(on_wall):
            wall_stripe = (((z_road + self._dist) * 0.22) % 1.0) < 0.45
            wall_col = pal["guardrail"] * (0.75 + 0.35 * wall_stripe[..., None])
            # Reflective red-white curve chevrons when curving sharply
            chevron = wall_stripe & (abs_u < 2.38)
            wall_col = wall_col + pal["edge_line"] * (chevron.astype(np.float32) * 0.38 * (0.7 + 0.8 * cowbell))[..., None]
            wall_col = wall_col * fog[..., None] + pal["sky_hor"] * (1.0 - fog)[..., None] * 0.45
            _blend(px, wall_col, on_wall.astype(np.float32))

        # Asphalt expressway deck (|u| < 2.24)
        on_road = road_rows & (abs_u < 2.24)
        if np.any(on_road):
            z_scroll = z_road + self._dist
            # Subtle fast-rushing asphalt rumble bands
            band = ((z_scroll * 0.25) % 1.0) < 0.5
            asph = np.where(band[..., None], pal["asphalt"], pal["asphalt_alt"])

            # Wet midnight streetlight reflections shimmering on asphalt every 18 units!
            lamp_phase = np.cos((z_scroll / 18.0) * math.tau)
            lamp_pool = np.maximum(0.0, lamp_phase) ** 4
            side_glint = np.exp(-((abs_u - 1.55) / 0.85) ** 2)
            asph = asph + pal["lamp"] * (lamp_pool * side_glint * (0.22 + 0.42 * cowbell))[..., None]

            # Solid outer shoulder lines (|u| ~ 2.02)
            shoulder = np.abs(abs_u - 2.02) < 0.065
            asph = asph + pal["edge_line"] * (shoulder.astype(np.float32) * (0.72 + 0.35 * cowbell))[..., None]

            # Dashed lane dividers at u = -1.0, 0.0, +1.0!
            dash = ((z_scroll * 0.14) % 1.0) < 0.46
            div_d = np.minimum(np.abs(u_road), np.abs(abs_u - 1.0))
            div_line = (div_d < 0.048) & dash
            # Double yellow/neon center accent on u = 0
            center_glow = (np.abs(u_road) < 0.032) & (~dash)
            asph = asph + pal["lane_line"] * (div_line.astype(np.float32) * 0.82)[..., None]
            asph = asph + pal["edge_line"] * (center_glow.astype(np.float32) * 0.22)[..., None]

            # Atmospheric horizon fog blend
            asph = asph * fog[..., None] + pal["sky_hor"] * (1.0 - fog)[..., None] * 0.55
            _blend(px, asph, on_road.astype(np.float32))

        # ------------------------------------------------------------------
        # 3. 3D Roadside Streetlights & Overhead Expressway Gantries (Back-to-Front)
        # ------------------------------------------------------------------
        lamp_spacing = 18.0
        gantry_spacing = 54.0
        first_lamp = math.ceil((self._dist + 2.6) / lamp_spacing) * lamp_spacing
        lamp_zs = []
        z_cur = first_lamp - self._dist
        while z_cur < 78.0:
            lamp_zs.append(z_cur)
            z_cur += lamp_spacing

        first_gantry = math.ceil((self._dist + 3.0) / gantry_spacing) * gantry_spacing
        gantry_zs = []
        gz_cur = first_gantry - self._dist
        while gz_cur < 80.0:
            gantry_zs.append(gz_cur)
            gz_cur += gantry_spacing

        # Draw streetlights back-to-front
        lamp_col = pal["lamp"] * (1.0 - 0.45 * cowbell) + pal["lamp_cowbell"] * (0.45 * cowbell)
        for z in reversed(lamp_zs):
            inv_z = 1.0 / max(z, 0.5)
            sc = focal * inv_z
            y_base = horizon_y + cam_h * inv_z
            y_top = horizon_y + (cam_h - 3.35) * inv_z
            if y_base < horizon_y or y_top > 1.05:
                continue
            b_z = float(self._bend(z))
            atten = math.exp(-z * 0.025)
            pole_r = max(px_scale * 0.55, 0.032 * sc)

            for side in (-1.0, 1.0):
                ux_pole = side * 2.42
                ux_head = side * 1.65
                sx_pole = x_vanish + (ux_pole + b_z - self._cam_x) * sc
                sx_head = x_vanish + (ux_head + b_z - self._cam_x) * sc
                if abs(sx_pole) > aspect + 0.4 and abs(sx_head) > aspect + 0.4:
                    continue

                # Restrict bounding box for speed!
                bx0 = max(0, int(((min(sx_pole, sx_head) - 0.35 * sc) / aspect * 0.5 + 0.5) * W) - 3)
                bx1 = min(W, int(((max(sx_pole, sx_head) + 0.35 * sc) / aspect * 0.5 + 0.5) * W) + 4)
                by0 = max(0, int(((y_top - 0.25 * sc) * 0.5 + 0.5) * H) - 3)
                by1 = min(H, int(((y_base + 0.12 * sc) * 0.5 + 0.5) * H) + 3)
                if bx0 >= bx1 or by0 >= by1:
                    continue

                sub_x = xn[by0:by1, bx0:bx1]
                sub_y = yn[by0:by1, bx0:bx1]
                sub_px = px[by0:by1, bx0:bx1]

                # Metallic pole + curved mast arm
                d_pole = _sd_capsule(sub_x, sub_y, sx_pole, y_base, sx_pole, y_top, pole_r)
                d_arm = _sd_capsule(sub_x, sub_y, sx_pole, y_top, sx_head, y_top + 0.05 * sc, pole_r * 0.85)
                pole_a = _aa(np.minimum(d_pole, d_arm), px_scale) * atten
                _blend(sub_px, np.array([0.24, 0.28, 0.36], dtype=np.float32), pole_a)

                # Glowing lamp fixture + cowbell-reactive volumetric light cone!
                d_lamp = np.hypot((sub_x - sx_head) * 0.75, sub_y - (y_top + 0.05 * sc))
                flare_r = max(0.015, 0.14 * sc) * (1.0 + 0.75 * cowbell)
                flare = np.exp(-((d_lamp / flare_r) ** 2)) * (0.75 + 1.15 * cowbell) * atten
                sub_px += lamp_col * flare[..., None]
                sub_px += np.array([1.0, 0.98, 0.92], dtype=np.float32) * (np.exp(-((d_lamp / (flare_r * 0.32)) ** 2)) * atten * (0.8 + 0.6 * cowbell))[..., None]

                # Soft downward volumetric streetlight cone
                dy_cone = sub_y - (y_top + 0.05 * sc)
                cone_h = max(0.05, y_base - y_top)
                in_cone = (dy_cone > 0.0) & (dy_cone < cone_h)
                if np.any(in_cone):
                    cw = 0.06 * sc + 0.42 * dy_cone
                    cone = np.exp(-((sub_x - sx_head) / np.maximum(cw, 1e-4)) ** 2) * (1.0 - dy_cone / cone_h) * in_cone
                    sub_px += lamp_col * (cone * (0.14 + 0.24 * cowbell) * atten)[..., None]

        # Draw overhead highway steel gantries + glowing expressway signs!
        for z in reversed(gantry_zs):
            inv_z = 1.0 / max(z, 0.6)
            sc = focal * inv_z
            y_base = horizon_y + cam_h * inv_z
            y_bar = horizon_y + (cam_h - 3.05) * inv_z
            if y_bar > 1.0 or y_base < horizon_y:
                continue
            b_z = float(self._bend(z))
            sx_l = x_vanish + (-2.48 + b_z - self._cam_x) * sc
            sx_r = x_vanish + (2.48 + b_z - self._cam_x) * sc
            atten = math.exp(-z * 0.020)

            by0 = max(0, int(((y_bar - 0.45 * sc) * 0.5 + 0.5) * H) - 2)
            by1 = min(H, int(((y_base + 0.05) * 0.5 + 0.5) * H) + 2)
            bx0 = max(0, int(((min(sx_l, sx_r) - 0.15 * sc) / aspect * 0.5 + 0.5) * W) - 2)
            bx1 = min(W, int(((max(sx_l, sx_r) + 0.15 * sc) / aspect * 0.5 + 0.5) * W) + 3)
            if bx0 >= bx1 or by0 >= by1:
                continue

            sub_x = xn[by0:by1, bx0:bx1]
            sub_y = yn[by0:by1, bx0:bx1]
            sub_px = px[by0:by1, bx0:bx1]

            truss_r = max(px_scale * 0.6, 0.065 * sc)
            d_pl = _sd_capsule(sub_x, sub_y, sx_l, y_base, sx_l, y_bar, truss_r)
            d_pr = _sd_capsule(sub_x, sub_y, sx_r, y_base, sx_r, y_bar, truss_r)
            d_beam = _sd_capsule(sub_x, sub_y, sx_l, y_bar, sx_r, y_bar, truss_r * 1.15)
            d_truss = np.minimum(d_beam, np.minimum(d_pl, d_pr))
            _blend(sub_px, np.array([0.16, 0.20, 0.28], dtype=np.float32) * atten, _aa(d_truss, px_scale))

            # Illuminated overhead highway sign board (center-left & center-right)
            for sux in (-0.85, 0.85):
                scx = x_vanish + (sux + b_z - self._cam_x) * sc
                d_sign = _sd_box(sub_x, sub_y, scx, y_bar + 0.04 * sc, 0.58 * sc, 0.24 * sc, 0.03 * sc)
                sign_a = _aa(d_sign, px_scale) * atten
                _blend(sub_px, pal["sign_bg"], sign_a)
                # Neon border & glowing text bars flashing on cowbell!
                border = np.exp(-((np.abs(d_sign) / max(px_scale * 0.9, 0.025 * sc)) ** 2)) * atten
                text_stripe = (
                    (np.abs(sub_y - (y_bar + 0.04 * sc)) < 0.07 * sc)
                    & (np.abs(sub_x - scx) < 0.42 * sc)
                    & ((((sub_x - scx) / max(0.08 * sc, 1e-4)) % 1.0) > 0.25)
                )
                glow_k = 0.65 + 1.10 * cowbell
                sub_px += pal["sign_neon"] * ((border * 0.7 + text_stripe.astype(np.float32) * 0.85) * glow_k * atten)[..., None]

        # ------------------------------------------------------------------
        # 4. Traffic Cars (Sorted Back-to-Front with Tail-Light Trails & Beams)
        # ------------------------------------------------------------------
        for car in sorted(self._traffic, key=lambda c: c.z, reverse=True):
            if car.z < 1.8 or car.z > 82.0:
                continue
            self._draw_traffic_car(
                px, xn, yn, px_scale, aspect, pal,
                car=car, horizon_y=horizon_y, cam_h=cam_h, focal=focal, x_vanish=x_vanish,
                cowbell=cowbell,
            )

        # ------------------------------------------------------------------
        # 5. Hero Sculpted JDM Sports Car (Lower Foreground + Exhaust Flames!)
        # ------------------------------------------------------------------
        self._draw_hero_car(
            px, xn, yn, px_scale, pal,
            horizon_y=horizon_y, cam_h=cam_h, focal=focal, x_vanish=x_vanish,
            kick_env=kick_env, sub_env=sub_env, cowbell=cowbell, is_drop=is_drop,
        )

        # ------------------------------------------------------------------
        # 6. Diagonal Rain / High-Speed Wind Streaks (Driven by hat_env!)
        # ------------------------------------------------------------------
        streak_gain = 0.14 + 0.55 * hat_env + 0.25 * energy
        if streak_gain > 0.16:
            # Vectorized evaluation of fast diagonal speed/rain streaks
            streak_col = pal["city_win2"] * 0.7 + np.array([0.45, 0.48, 0.55], dtype=np.float32) * 0.3
            for i in range(len(self._rain_x)):
                prog = (self.t * float(self._rain_spd[i]) + float(self._rain_y[i])) % 1.0
                # Radial streak flying outward from vanishing point
                rx0 = float(self._rain_x[i])
                ry0 = -0.95 + prog * 1.45
                dx = (rx0 - x_vanish) * 0.16
                dy_s = 0.14 + 0.08 * hat_env
                ax, ay = rx0 * (0.35 + 0.85 * prog), ry0
                bx, by = ax + dx, ay + dy_s
                if abs(ax) > aspect + 0.2 and abs(bx) > aspect + 0.2:
                    continue
                x0 = max(0, int(((min(ax, bx) - 0.03) / aspect * 0.5 + 0.5) * W) - 1)
                x1 = min(W, int(((max(ax, bx) + 0.03) / aspect * 0.5 + 0.5) * W) + 2)
                y0 = max(0, int(((min(ay, by) - 0.03) * 0.5 + 0.5) * H) - 1)
                y1 = min(H, int(((max(ay, by) + 0.03) * 0.5 + 0.5) * H) + 2)
                if x0 >= x1 or y0 >= y1:
                    continue
                d_s = _sd_capsule(xn[y0:y1, x0:x1], yn[y0:y1, x0:x1], ax, ay, bx, by, px_scale * 0.42)
                px[y0:y1, x0:x1] += streak_col * (_aa(d_s, px_scale) * streak_gain * 0.55)[..., None]

        np.clip(px, 0.0, 1.0, out=px)
        return px

    def _draw_traffic_car(
        self,
        px: np.ndarray,
        xn: np.ndarray,
        yn: np.ndarray,
        px_scale: float,
        aspect: float,
        pal: dict,
        *,
        car: _TrafficCar,
        horizon_y: float,
        cam_h: float,
        focal: float,
        x_vanish: float,
        cowbell: float,
    ) -> None:
        H, W = px.shape[0], px.shape[1]
        z = car.z
        inv_z = 1.0 / max(z, 0.8)
        sc = focal * inv_z
        b_z = float(self._bend(z))
        sx = x_vanish + (car.x + b_z - self._cam_x) * sc
        y_ground = horizon_y + cam_h * inv_z
        cw = car.width * 0.52 * sc
        ch = car.height * 0.52 * sc
        if cw < px_scale * 0.25 or abs(sx) > aspect + cw * 3.0:
            return

        atten = math.exp(-z * 0.022)
        cy = y_ground - ch

        # Bounding box including tail-light bloom & forward headlight pool
        bx0 = max(0, int(((sx - cw * 2.2) / aspect * 0.5 + 0.5) * W) - 2)
        bx1 = min(W, int(((sx + cw * 2.2) / aspect * 0.5 + 0.5) * W) + 3)
        by0 = max(0, int(((y_ground - ch * 2.6) * 0.5 + 0.5) * H) - 2)
        by1 = min(H, int(((y_ground + ch * 1.1) * 0.5 + 0.5) * H) + 3)
        if bx0 >= bx1 or by0 >= by1:
            return

        sub_x = xn[by0:by1, bx0:bx1]
        sub_y = yn[by0:by1, bx0:bx1]
        sub_px = px[by0:by1, bx0:bx1]

        # Subtle forward headlight pool cast onto road just ahead of car
        d_beam = np.hypot((sub_x - sx) / max(cw * 1.5, 1e-4), (sub_y - (y_ground - ch * 0.15)) / max(ch * 0.65, 1e-4))
        sub_px += np.array([1.0, 0.92, 0.72], dtype=np.float32) * (np.exp(-d_beam * d_beam * 1.8) * 0.16 * atten)[..., None]

        # Dark shadow beneath chassis
        d_sh = _sd_box(sub_x, sub_y, sx, y_ground - ch * 0.05, cw * 1.08, ch * 0.18, ch * 0.08)
        _blend(sub_px, np.array([0.015, 0.015, 0.025], dtype=np.float32), _aa(d_sh, px_scale) * 0.85 * atten)

        # Lower body + upper greenhouse cabin
        d_body = _sd_box(sub_x, sub_y, sx, y_ground - ch * 0.62, cw, ch * 0.54, ch * 0.16)
        d_cab = _sd_box(sub_x, sub_y, sx, y_ground - ch * 1.38, cw * 0.74, ch * 0.42, ch * 0.16)
        body_a = _aa(np.minimum(d_body, d_cab), px_scale)
        base_col = _TRAFFIC_COLORS[car.color_idx] * (0.85 + 0.65 * atten)
        # Roof & shoulder metallic glint
        glint = np.exp(-((sub_y - (y_ground - ch * 1.72)) / max(ch * 0.24, 1e-4)) ** 2) * body_a
        car_col = np.clip(base_col + pal["lamp"] * (glint * (0.40 + 0.35 * cowbell))[..., None], 0.0, 1.0)
        _blend(sub_px, car_col, body_a)

        # Rear tinted windshield
        d_win = _sd_box(sub_x, sub_y, sx, y_ground - ch * 1.34, cw * 0.58, ch * 0.25, ch * 0.06)
        _blend(sub_px, np.array([0.04, 0.06, 0.12], dtype=np.float32), _aa(d_win, px_scale) * 0.92)

        # Blazing twin crimson tail-lights + glowing bloom + streaking crimson tail trails!
        ly = y_ground - ch * 0.68
        for side in (-1.0, 1.0):
            lx = sx + side * cw * 0.66
            d_tl = _sd_box(sub_x, sub_y, lx, ly, cw * 0.25, ch * 0.13, ch * 0.04)
            _blend(sub_px, np.array([1.0, 0.28, 0.34], dtype=np.float32), _aa(d_tl, px_scale))
            # Soft glowing red bloom + downward asphalt light trail streak
            d_g = np.hypot((sub_x - lx) / max(cw * 0.62, 1e-4), (sub_y - ly) / max(ch * 0.52, 1e-4))
            sub_px += pal["tail"] * (np.exp(-d_g * d_g * 1.45) * 0.82 * atten)[..., None]
            d_ref = np.hypot((sub_x - lx) / max(cw * 0.50, 1e-4), (sub_y - (y_ground + ch * 0.42)) / max(ch * 0.72, 1e-4))
            sub_px += pal["tail"] * (np.exp(-d_ref * d_ref * 1.5) * 0.48 * atten)[..., None]

    def _draw_hero_car(
        self,
        px: np.ndarray,
        xn: np.ndarray,
        yn: np.ndarray,
        px_scale: float,
        pal: dict,
        *,
        horizon_y: float,
        cam_h: float,
        focal: float,
        x_vanish: float,
        kick_env: float,
        sub_env: float,
        cowbell: float,
        is_drop: bool,
    ) -> None:
        H, W = px.shape[0], px.shape[1]
        z_hero = 3.9
        inv_z = 1.0 / z_hero
        sc = focal * inv_z
        b_z = float(self._bend(z_hero))
        hx = x_vanish + (self._hero_x + b_z - self._cam_x) * sc
        # Keep hero smoothly framed inside viewport
        hx = max(-self._aspect * 0.65, min(self._aspect * 0.65, hx))
        hy = 0.72 + 0.018 * self._kick_jolt

        # Realistic body roll & subtle yaw shift from lane weaving!
        roll = max(-0.13, min(0.13, -self._hero_vx * 0.022))
        ca, sa = math.cos(roll), math.sin(roll)

        # Bounding box around hero car + trails/flames
        bx0 = max(0, int(((hx - 0.62) / self._aspect * 0.5 + 0.5) * W) - 2)
        bx1 = min(W, int(((hx + 0.62) / self._aspect * 0.5 + 0.5) * W) + 3)
        by0 = max(0, int(((hy - 0.38) * 0.5 + 0.5) * H) - 2)
        by1 = min(H, int(((hy + 0.32) * 0.5 + 0.5) * H) + 2)
        if bx0 >= bx1 or by0 >= by1:
            return

        sub_x = xn[by0:by1, bx0:bx1]
        sub_y = yn[by0:by1, bx0:bx1]
        sub_px = px[by0:by1, bx0:bx1]

        # Rotated car-local coordinates (cx, cy)
        dx = sub_x - hx
        dy = sub_y - hy
        cx = dx * ca - dy * sa
        cy = dx * sa + dy * ca

        # Neon underglow reflecting on asphalt underneath the car!
        ug_d = np.hypot(cx / 0.36, (cy - 0.13) / 0.075)
        ug_int = 0.42 + 0.45 * sub_env + 0.25 * cowbell
        sub_px += pal["hero_underglow"] * (np.exp(-ug_d * ug_d * 1.4) * ug_int)[..., None]

        # Crimson streaming tail-light trails curving behind the rear corners during weaves!
        drift_slip = -self._hero_vx * 0.055
        for side in (-1.0, 1.0):
            tx0, ty0 = side * 0.22, -0.02
            tx1, ty1 = side * 0.29 + drift_slip, 0.26
            d_tr = _sd_capsule(cx, cy, tx0, ty0, tx1, ty1, 0.026)
            tr_fade = np.clip(1.0 - (cy - ty0) / 0.28, 0.0, 1.0) * (cy >= ty0 - 0.01)
            sub_px += pal["tail"] * (np.exp(-np.maximum(d_tr, 0.0) * 32.0) * tr_fade * (0.45 + 0.40 * kick_env))[..., None]

        # Dark planted wide rear tires (left & right)
        d_tl = _sd_box(cx, cy, -0.245, 0.095, 0.068, 0.068, 0.018)
        d_tr_w = _sd_box(cx, cy, 0.245, 0.095, 0.068, 0.068, 0.018)
        _blend(sub_px, np.array([0.04, 0.04, 0.06], dtype=np.float32), _aa(np.minimum(d_tl, d_tr_w), px_scale))

        # Tire sparks spraying when weaving hard!
        weave_mag = abs(self._hero_vx)
        if weave_mag > 0.35 or self._near_miss > 0.15:
            spark_int = min(1.0, weave_mag * 0.45 + self._near_miss * 0.7)
            s_dir = -1.0 if self._hero_vx > 0 else 1.0
            for k in range(5):
                ang = 0.25 + k * 0.22 + math.sin(self.t * 28.0 + k * 2.1) * 0.18
                slen = 0.08 + ((self.t * 5.0 + k * 0.37) % 1.0) * 0.16 * spark_int
                sx0 = (0.24 if s_dir > 0 else -0.24)
                sy0 = 0.135
                sx1 = sx0 + s_dir * math.cos(ang) * slen
                sy1 = sy0 - math.sin(ang) * slen * 0.55
                d_sp = _sd_capsule(cx, cy, sx0, sy0, sx1, sy1, px_scale * 0.55)
                sub_px += np.array([1.0, 0.74, 0.26], dtype=np.float32) * (_aa(d_sp, px_scale) * spark_int * 0.95)[..., None]

        # Sculpted JDM widebody lower chassis + tapered upper fenders
        fender_taper = np.where(cy < 0.0, 1.0 + 0.62 * (-cy), 1.0)
        d_chassis = _sd_box(cx * fender_taper, cy, 0.0, 0.012, 0.325, 0.105, 0.036)
        # Rear cabin greenhouse
        cab_taper = np.where(cy < -0.08, 1.0 + 1.35 * (-cy - 0.08), 1.0)
        d_cabin = _sd_box(cx * cab_taper, cy, 0.0, -0.115, 0.235, 0.085, 0.040)
        body_d = np.minimum(d_chassis, d_cabin)
        body_a = _aa(body_d, px_scale)

        # Metallic JDM bodywork shading (dark lower diffuser -> vivid midbody -> glossy roof highlight)
        shade_y = np.clip((-cy + 0.10) / 0.30, 0.0, 1.0)[..., None]
        rim_x = np.clip((np.abs(cx) - 0.18) / 0.16, 0.0, 1.0)[..., None]
        body_col = (
            pal["hero_body"] * (0.55 + 0.65 * shade_y)
            + pal["hero_hi"] * (0.28 * (shade_y ** 2) + 0.22 * rim_x)
            + pal["lamp"] * (0.20 * cowbell * shade_y)
        )
        _blend(sub_px, np.clip(body_col, 0.0, 1.0), body_a)

        # Rear diffuser panel & license plate alcove
        d_diff = _sd_box(cx, cy, 0.0, 0.088, 0.215, 0.036, 0.010)
        _blend(sub_px, np.array([0.05, 0.055, 0.085], dtype=np.float32), _aa(d_diff, px_scale) * body_a)
        d_plate = _sd_box(cx, cy, 0.0, 0.048, 0.052, 0.020, 0.004)
        _blend(sub_px, np.array([0.85, 0.88, 0.94], dtype=np.float32), _aa(d_plate, px_scale))

        # Tinted slanted rear windshield with passing streetlight specular reflection!
        d_glass = _sd_box(cx * cab_taper, cy, 0.0, -0.118, 0.175, 0.052, 0.020)
        glass_a = _aa(d_glass, px_scale) * body_a
        streak_glint = np.exp(-(((cx + cy * 0.7 - math.sin(self.t * 3.0) * 0.08) / 0.045) ** 2))
        glass_col = np.array([0.04, 0.06, 0.11], dtype=np.float32) + pal["lamp"] * (streak_glint * (0.28 + 0.38 * cowbell))[..., None]
        _blend(sub_px, glass_col, glass_a)

        # Iconic JDM GT Rear Wing / Spoiler on twin struts!
        strut_l = _sd_capsule(cx, cy, -0.17, -0.05, -0.19, -0.135, 0.011)
        strut_r = _sd_capsule(cx, cy, 0.17, -0.05, 0.19, -0.135, 0.011)
        wing_bar = _sd_box(cx, cy, 0.0, -0.145, 0.315, 0.017, 0.008)
        end_l = _sd_box(cx, cy, -0.315, -0.145, 0.015, 0.032, 0.005)
        end_r = _sd_box(cx, cy, 0.315, -0.145, 0.015, 0.032, 0.005)
        d_wing = np.minimum(np.minimum(wing_bar, np.minimum(strut_l, strut_r)), np.minimum(end_l, end_r))
        wing_a = _aa(d_wing, px_scale)
        _blend(sub_px, np.array([0.08, 0.09, 0.14], dtype=np.float32) + pal["hero_hi"] * 0.18, wing_a)

        # Twin Iconic Sculpted JDM Tail-Lights (GT-R twin rings / wide LED blades)
        vname = self.variants[self.variant % len(self.variants)]
        for side in (-1.0, 1.0):
            if vname == "wangan":
                # Iconic Skyline GT-R twin round glowing tail-lights per side!
                for off_x, r_ring in ((0.185, 0.030), (0.255, 0.026)):
                    lx = side * off_x
                    ly = -0.010
                    dr = np.hypot(cx - lx, cy - ly)
                    ring = np.exp(-((dr - r_ring * 0.68) / 0.012) ** 2)
                    core = _aa(dr - r_ring, px_scale)
                    _blend(sub_px, np.array([0.45, 0.04, 0.08], dtype=np.float32), core)
                    sub_px += np.array([1.0, 0.20, 0.25], dtype=np.float32) * (ring * 1.15)[..., None]
                    sub_px += pal["tail"] * (np.exp(-(dr / 0.095) ** 2) * 0.45)[..., None]
            else:
                # Sleek wideblade JDM LED tail-lights
                lx = side * 0.21
                ly = -0.010
                d_tl = _sd_box(cx, cy, lx, ly, 0.075, 0.022, 0.009)
                _blend(sub_px, np.array([1.0, 0.28, 0.38], dtype=np.float32), _aa(d_tl, px_scale))
                d_g = np.hypot((cx - lx) / 0.12, (cy - ly) / 0.065)
                sub_px += pal["tail"] * (np.exp(-d_g * d_g * 1.5) * 0.72)[..., None]

        # Twin Chrome Exhaust Tips + Roaring Backfire Flame Pops on kick_env / sub_env!
        flame_lvl = self._exhaust_pop + (0.28 if is_drop else 0.0)
        for side in (-1.0, 1.0):
            ex = side * 0.155
            ey = 0.096
            d_pipe = np.hypot(cx - ex, cy - ey) - 0.018
            _blend(sub_px, np.array([0.35, 0.38, 0.45], dtype=np.float32), _aa(d_pipe, px_scale))
            if flame_lvl > 0.22:
                flen = (0.04 + 0.14 * flame_lvl) * (0.85 + 0.25 * math.sin(self.t * 45.0 + side))
                # Conical roaring flame shooting down-back out of tailpipe
                fy = cy - ey
                in_f = (fy >= -0.01) & (fy <= flen)
                if np.any(in_f):
                    fprog = np.clip(fy / max(flen, 1e-4), 0.0, 1.0)
                    fw = 0.024 * (1.0 - 0.72 * fprog) + 0.008
                    fmask = np.exp(-((cx - ex) / np.maximum(fw, 1e-4)) ** 2) * (1.0 - fprog) * in_f
                    # Electric blue-white core -> hot orange-amber outer fire!
                    blue_core = np.exp(-((fprog / 0.35) ** 2)) * np.exp(-((cx - ex) / 0.014) ** 2) * in_f
                    sub_px += np.array([1.0, 0.48, 0.12], dtype=np.float32) * (fmask * flame_lvl * 1.4)[..., None]
                    sub_px += np.array([0.65, 0.90, 1.0], dtype=np.float32) * (blue_core * flame_lvl * 1.3)[..., None]

    # ----------------------------------------------------------------------
    # Crisp ASCII Drift / Cockpit HUD Overlay
    # ----------------------------------------------------------------------
    def draw_overlay(self, cv, telem=None) -> None:
        w, h = cv.w, cv.h
        if w < 44 or h < 14:
            return
        pal = self._variant_palette()
        hud_c = pal["hud"]
        warn_c = pal["hud_warn"]
        dim_c = (hud_c[0] * 0.45, hud_c[1] * 0.45, hud_c[2] * 0.45)

        energy = float(getattr(telem, "energy", 0.5)) if telem else 0.5
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False

        # Compute realistic Wangan Midnight JDM speedo readout (190..318 KM/H) + gear + RPM
        kmh = min(326, int(self._speed * 3.85 + 16.0 * self._fov_warp))
        gear = 4 if kmh < 205 else (5 if kmh < 258 else 6)
        rpm_norm = max(0.30, min(1.0, ((kmh - (gear - 1) * 44) / 72.0) + 0.15 * self._exhaust_pop))

        # Bottom-right crisp digital speedo & RPM bar (clear of bottom HUD bar at h-1)
        by = h - 4
        if by < 2:
            return
        spd_str = f"{kmh:3d} KM/H"
        gear_str = f"G{gear}"
        tag = "CUT!" if self._near_miss > 0.25 else ("BOOST" if (is_drop or self._fov_warp > 0.65) else "DRIFT")
        tag_c = warn_c if (self._near_miss > 0.25 or is_drop) else hud_c

        rx = w - 23
        if rx > 2:
            cv.shade(rx - 2, by, 23, 3, 0.22)
            cv.fill(rx - 2, by, 23, 3, " ")
            cv.text(rx, by, spd_str, (1.0, 0.98, 0.92))
            cv.text(rx + 10, by, gear_str, hud_c)
            cv.text(rx + 13, by, f"{tag:>5}", tag_c)

            # 14-cell smooth unicode RPM gauge
            cv.text(rx, by + 1, "RPM ", dim_c)
            bar_w = 14
            full = rpm_norm * bar_w
            for i in range(bar_w):
                fill = full - i
                col = warn_c if i >= bar_w - 3 else hud_c
                if fill >= 1.0:
                    cv.put(rx + 4 + i, by + 1, "█", col)
                elif fill > 0.0:
                    cv.put(rx + 4 + i, by + 1, _PARTIAL[int(fill * 8)], col)
                else:
                    cv.put(rx + 4 + i, by + 1, "·", dim_c)

        # Bottom-left compact 4-lane expressway weave radar (only when wide enough)
        if w >= 66:
            lx = 2
            cv.shade(lx, by, 18, 3, 0.22)
            cv.fill(lx, by, 18, 3, " ")
            cv.text(lx + 1, by, "EXPRESSWAY 4L", dim_c)
            # Draw 4 lane slots showing hero ▲ and approaching car ▪
            lane_cells = ["·", "·", "·", "·"]
            for car in self._traffic:
                if 3.5 <= car.z <= 28.0:
                    lane_cells[car.lane] = "▪"
            lane_cells[self._hero_lane] = "▲"
            cv.text(lx + 1, by + 1, "[", dim_c)
            for li, sym in enumerate(lane_cells):
                col = (1.0, 0.95, 0.50) if sym == "▲" else (warn_c if sym == "▪" else dim_c)
                cv.put(lx + 2 + li * 3, by + 1, sym, col)
                if li < 3:
                    cv.put(lx + 4 + li * 3, by + 1, "│", dim_c)
            cv.text(lx + 14, by + 1, "]", dim_c)
