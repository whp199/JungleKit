# SPDX-License-Identifier: AGPL-3.0-or-later
"""Wave Race Jetskis — Wave Race 64-style 3D jetski racing with Gemma, Neon, Kimi & Dipsy.

Features:
  - Single-source-of-truth 3D Stokes ocean swell heightfield (`WaveField`) with exact
    analytic LUT normals, crest occlusion, Fresnel sky reflection, sunlit glitter paths,
    whitecap foam, and Kelvin V-shaped trailing foam wakes hugging every wave!
  - Four JungleKit girls (Gemma-chan, Neon-chan, Kimi-chan & Dipsy) dynamically carving
    on sculpted 3D personal watercraft around Red (pass-right) & Yellow (pass-left) slalom
    buoys, launching off floating chevron jump ramps to stomp mid-air tricks (Barrel Roll,
    Backflip, 360° Spin, Superman Air) with towering whitewater splashdowns!
  - Three iconic Wave Race 64-inspired courses (`variants`):
      1. `dolphin_park`  — Sunny turquoise lagoon, palm islands & leaping 3D dolphins
      2. `sunset_bay`    — Golden-hour swells, striped harbor lighthouse & timber piers
      3. `twilight_city` — Neon night harbor skyline reflections & sweeping searchlights
  - Four smoothly cycling cinematic cameras (`chase`, `skim_carve`, `ramp_hero`,
    `harbor_sweep`) with automatic big-air ramp framing & audio-reactive chop/turbo FX.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..telemetry import Telemetry
from ..util import periodic_noise
from ._characters import CLAUDE, GEMMA, NEON, draw_claude_3d, draw_gemma_3d, draw_neon_3d
from ._characters_llms import DIPSY, KIMI, draw_dipsy_3d, draw_kimi_3d
from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_GLOW,
    MAT_METAL,
    MAT_SKY,
    MAT_SNOW,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WATER,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_vignette,
    blit_semantic,
    draw_line_3d,
    draw_volumetric_beam_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
    v3,
)
from .base import Scene
from .jetski_world import (
    ARCH_TEMPLATES,
    BUOY_TEMPLATES,
    DOLPHIN_TEMPLATE,
    JETSKI_TEMPLATES,
    LIGHTHOUSE_TEMPLATE,
    PALM_ISLAND_TEMPLATES,
    PIER_TEMPLATE,
    RAMP_TEMPLATE,
    SKYLINE_TEMPLATES,
    StreamingWaterCourse,
    WaveField,
)

# -----------------------------------------------------------------------------
# Module-level precomputed noise, stars & look palettes (zero per-frame allocs!)
# -----------------------------------------------------------------------------
_CLOUD_TEX = periodic_noise(128, 128, beta=2.5, seed=6464)

_STAR_RNG = np.random.default_rng(1996)
_STAR_DIRS = normalize3(_STAR_RNG.normal(0.0, 1.0, (140, 3)).astype(F32))
_STAR_DIRS[:, 1] = np.abs(_STAR_DIRS[:, 1]) * F32(0.85) + F32(0.06)
_STAR_DIRS = normalize3(_STAR_DIRS)
_STAR_PH = _STAR_RNG.uniform(0.0, math.tau, 140).astype(F32)
_STAR_SZ = _STAR_RNG.uniform(0.55, 1.25, 140).astype(F32)
_STAR_PAL = np.array(
    [hex_rgb("#ffffff"), hex_rgb("#b8e6ff"), hex_rgb("#ffe6b4"), hex_rgb("#ffb8f0")],
    F32,
)
_STAR_COLS = _STAR_PAL[_STAR_RNG.integers(0, 4, 140)]

_TRAIL_N = 36
_MAX_SPRAY = 220
_CAM_MODES = ("chase", "skim_carve", "ramp_hero", "harbor_sweep")
_CAM_DURATION = 11.5

_LOOKS = {
    "dolphin_park": {
        "label": "DOLPHIN PARK",
        "sky_zen": hex_rgb("#0a48c0"),
        "sky_mid": hex_rgb("#349cf6"),
        "sky_hor": hex_rgb("#b0ecff"),
        "fog": hex_rgb("#9ee4fa"),
        "sun_dir": normalize3(v3(0.46, 0.44, -0.77)),
        "light_dir": normalize3(v3(0.52, 0.72, 0.46)),
        "light_col": hex_rgb("#fff8e4"),
        "sun_col": hex_rgb("#fffbe0"),
        "sun_halo": hex_rgb("#88dcff"),
        "amb_sky": hex_rgb("#4888d4"),
        "amb_gnd": hex_rgb("#1c5878"),
        "cloud_hi": hex_rgb("#ffffff"),
        "cloud_lo": hex_rgb("#96c8ec"),
        "water_deep": hex_rgb("#043068"),
        "water_mid": hex_rgb("#0874b0"),
        "water_crest": hex_rgb("#22dcd4"),
        "water_refl": hex_rgb("#78d8ff"),
        "spec_col": hex_rgb("#fff8dc"),
        "foam_col": hex_rgb("#f4ffff"),
        "wake_col": hex_rgb("#f8ffff"),
        "spray_col": hex_rgb("#f4fdff"),
        "shadow_col": hex_rgb("#031c3e"),
        "ridge_col": hex_rgb("#469c98"),
        "chop_base": 1.00,
        "night": False,
        "bloom_th": 0.86,
        "bloom_str": 0.20,
        "exposure": 1.00,
        "vignette": 0.11,
        "hud_fg": (0.96, 0.99, 1.0),
        "hud_acc": (0.28, 0.95, 1.0),
        "hud_gold": (1.0, 0.88, 0.28),
    },
    "sunset_bay": {
        "label": "SUNSET BAY",
        "sky_zen": hex_rgb("#1c1448"),
        "sky_mid": hex_rgb("#b84270"),
        "sky_hor": hex_rgb("#ff9848"),
        "fog": hex_rgb("#e68e5a"),
        "sun_dir": normalize3(v3(0.24, 0.16, -0.96)),
        "light_dir": normalize3(v3(0.42, 0.48, -0.77)),
        "light_col": hex_rgb("#ffcf92"),
        "sun_col": hex_rgb("#fff2ba"),
        "sun_halo": hex_rgb("#ff7c3a"),
        "amb_sky": hex_rgb("#7c4a6c"),
        "amb_gnd": hex_rgb("#26364e"),
        "cloud_hi": hex_rgb("#ffd69c"),
        "cloud_lo": hex_rgb("#6e3a6c"),
        "water_deep": hex_rgb("#0b1a3c"),
        "water_mid": hex_rgb("#164c6e"),
        "water_crest": hex_rgb("#429ea0"),
        "water_refl": hex_rgb("#f29660"),
        "spec_col": hex_rgb("#ffd66c"),
        "foam_col": hex_rgb("#ffe6cc"),
        "wake_col": hex_rgb("#fff0dc"),
        "spray_col": hex_rgb("#ffebd4"),
        "shadow_col": hex_rgb("#080e24"),
        "ridge_col": hex_rgb("#663454"),
        "chop_base": 1.12,
        "night": False,
        "bloom_th": 0.80,
        "bloom_str": 0.26,
        "exposure": 1.02,
        "vignette": 0.15,
        "hud_fg": (1.0, 0.96, 0.90),
        "hud_acc": (1.0, 0.74, 0.36),
        "hud_gold": (1.0, 0.90, 0.38),
    },
    "twilight_city": {
        "label": "TWILIGHT CITY",
        "sky_zen": hex_rgb("#030616"),
        "sky_mid": hex_rgb("#091538"),
        "sky_hor": hex_rgb("#1a2d62"),
        "fog": hex_rgb("#142552"),
        "sun_dir": normalize3(v3(-0.34, 0.38, -0.86)),
        "light_dir": normalize3(v3(-0.46, 0.70, 0.54)),
        "light_col": hex_rgb("#96c4ff"),
        "sun_col": hex_rgb("#e4f2ff"),
        "sun_halo": hex_rgb("#3a70bc"),
        "amb_sky": hex_rgb("#243e78"),
        "amb_gnd": hex_rgb("#0c1836"),
        "cloud_hi": hex_rgb("#2a4278"),
        "cloud_lo": hex_rgb("#0e1a3a"),
        "water_deep": hex_rgb("#030a20"),
        "water_mid": hex_rgb("#0a2454"),
        "water_crest": hex_rgb("#1c64a4"),
        "water_refl": hex_rgb("#26589e"),
        "spec_col": hex_rgb("#b0e8ff"),
        "foam_col": hex_rgb("#88f2ff"),
        "wake_col": hex_rgb("#7ef8ff"),
        "spray_col": hex_rgb("#b4f8ff"),
        "shadow_col": hex_rgb("#020512"),
        "ridge_col": hex_rgb("#0e1836"),
        "chop_base": 1.24,
        "night": True,
        "bloom_th": 0.72,
        "bloom_str": 0.28,
        "exposure": 1.03,
        "vignette": 0.17,
        "hud_fg": (0.88, 0.97, 1.0),
        "hud_acc": (0.24, 0.95, 1.0),
        "hud_gold": (1.0, 0.44, 0.86),
    },
}

_C_NEON_CYN = hex_rgb("#2af2ff")
_C_NEON_PNK = hex_rgb("#ff48d4")
_C_NEON_GLD = hex_rgb("#ffd858")
_C_LIGHT_BEAM = hex_rgb("#ffdf88")
_C_GULL = hex_rgb("#482240")
_C_ZERO3 = np.zeros(3, F32)


def _rot_ypr(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Exact match to `_characters._rot_matrix` (local +Z forward, +Y up, +X left)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        (
            (cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp),
            (cp * sr, cp * cr, -sp),
            (-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp),
        ),
        F32,
    )


def _sample_cloud_bilinear(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    uf = u + F32(4096.0)
    vf = v + F32(4096.0)
    iu0 = uf.astype(I32)
    iv0 = vf.astype(I32)
    fx = uf - iu0.astype(F32)
    fy = vf - iv0.astype(F32)
    x0 = iu0 & 127
    y0 = iv0 & 127
    x1 = (x0 + 1) & 127
    y1 = (y0 + 1) & 127
    tex = _CLOUD_TEX
    a0 = tex[y0, x0]
    a1 = tex[y0, x1]
    b0 = tex[y1, x0]
    b1 = tex[y1, x1]
    top = a0 + (a1 - a0) * fx
    bot = b0 + (b1 - b0) * fx
    return top + (bot - top) * fy


@dataclass
class _JetskiRacer:
    key: str                  # "gemma", "neon", "kimi", "dipsy"
    display: str
    s: float
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    speed: float = 24.0
    yaw: float = math.pi
    pitch: float = 0.0
    roll: float = 0.0
    hair_sway: float = 0.0
    pref_lat: float = 0.0
    pace_phase: float = 0.0
    pace_freq: float = 0.35
    turbo_t: float = 0.0
    airborne: bool = False
    air_t: float = 0.0
    air_dur: float = 1.15
    air_h: float = 0.0
    trick_kind: str = "barrel_roll"
    trick_dir: float = 1.0
    trick_label: str = ""
    last_ramp_id: int = -1
    last_buoy_id: int = -1
    standing: float = 0.0     # >0.5 means standing dynamically in footwells!
    wake_tint: np.ndarray = field(default_factory=lambda: hex_rgb("#f0feff"))

    # Fixed-size wake ring buffer (zero allocations!)
    tr_s: np.ndarray = field(default_factory=lambda: np.zeros(_TRAIL_N, np.float64))
    tr_x: np.ndarray = field(default_factory=lambda: np.zeros(_TRAIL_N, F32))
    tr_g: np.ndarray = field(default_factory=lambda: np.zeros(_TRAIL_N, F32))
    tr_c: np.ndarray = field(default_factory=lambda: np.zeros(_TRAIL_N, F32))
    tr_head: int = 0
    tr_len: int = 0

    def push_wake(self, s: float, x: float, grounded: float, carve: float) -> None:
        i = self.tr_head
        self.tr_s[i] = s
        self.tr_x[i] = F32(x)
        self.tr_g[i] = F32(grounded)
        self.tr_c[i] = F32(carve)
        self.tr_head = (i + 1) % _TRAIL_N
        if self.tr_len < _TRAIL_N:
            self.tr_len += 1

    def ordered_wake(self, s_origin: float, x_origin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        n = self.tr_len
        if n < 3:
            return None
        if n < _TRAIL_N:
            ds = (self.tr_s[:n] - s_origin).astype(F32)
            wx = (self.tr_x[:n] - F32(x_origin)).astype(F32)
            g = self.tr_g[:n]
            c = self.tr_c[:n]
        else:
            h = self.tr_head
            ds = np.concatenate((self.tr_s[h:] - s_origin, self.tr_s[:h] - s_origin)).astype(F32)
            wx = np.concatenate((self.tr_x[h:], self.tr_x[:h])) - F32(x_origin)
            g = np.concatenate((self.tr_g[h:], self.tr_g[:h]))
            c = np.concatenate((self.tr_c[h:], self.tr_c[:h]))
        # Local z = -ds (monotonically DECREASING from oldest tail to newest stern -> reverse for np.interp!)
        z_asc = -ds[::-1]
        return z_asc, wx[::-1], g[::-1], c[::-1]


class JetskiScene(Scene):
    key = "jetski"
    title = "Wave Race Jetskis"
    subtitle = "Wave Race 64-style jetski racing with Gemma, Neon, Kimi & Dipsy"
    default_genre = "liquid"
    kind = "pixels"
    ramp = "water"
    bgfill = 0.28
    gamma = 0.94
    floor = 0.05
    edges = False
    variants = ("dolphin_park", "sunset_bay", "twilight_city")
    variant_labels = ("Dolphin Park", "Sunset Bay", "Twilight City")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fb: FrameBuffer3D | None = None
        self._cam: Camera3D | None = None
        self._held = None
        self._courses: dict[str, StreamingWaterCourse] = {}

        # Race & camera state
        self._s_anchor: float = 0.0
        self._x_anchor: float = 0.0
        self._chop: float = 1.0
        self._cam_idx: int = 0
        self._cam_timer: float = 0.0
        self._cam_roll: float = 0.0
        self._cam_shake: float = 0.0
        self._cam_air_lift: float = 0.0
        self._cam_pos_sm: np.ndarray | None = None
        self._cam_tgt_sm: np.ndarray | None = None

        # Wave Race 64 HUD telemetry
        self._place: int = 1
        self._lap: int = 1
        self._power_pips: int = 3       # 0..5 Wave Race "MAX POWER" buoy combo!
        self._trick_banner: str = ""
        self._trick_banner_t: float = 0.0
        self._trick_land_flash: float = 0.0
        self._last_drop: bool = False
        self._drop_ramp_cd: float = 0.0
        self._last_kick_hits: int = 0

        # Fixed-size spray / rooster-tail / splash particle pool (zero realloc!)
        self._sp_pos = np.zeros((_MAX_SPRAY, 3), F32)
        self._sp_vel = np.zeros((_MAX_SPRAY, 3), F32)
        self._sp_age = np.ones(_MAX_SPRAY, F32)
        self._sp_life = np.ones(_MAX_SPRAY, F32)
        self._sp_rad = np.full(_MAX_SPRAY, 0.14, F32)
        self._sp_tint = np.zeros(_MAX_SPRAY, U8)   # 0=foam, 1=cyan, 2=pink, 3=gold
        self._sp_cur: int = 0

        self._racers: list[_JetskiRacer] = []
        self._reset_race()

    def _get_course(self) -> StreamingWaterCourse:
        vname = self.variants[self.variant % len(self.variants)]
        c = self._courses.get(vname)
        if c is None:
            seed = int(self.rng.integers(0, 1_000_000_000))
            c = StreamingWaterCourse(vname, seed=seed)
            self._courses[vname] = c
        return c

    def _reset_race(self) -> None:
        self._s_anchor = 8.0
        self._x_anchor = 0.0
        self._cam_idx = 0
        self._cam_timer = 0.0
        self._cam_roll = 0.0
        self._cam_shake = 0.0
        self._cam_air_lift = 0.0
        self._cam_pos_sm = None
        self._cam_tgt_sm = None
        self._place = 1
        self._lap = 1
        self._power_pips = 3
        self._trick_banner = ""
        self._trick_banner_t = 0.0
        self._trick_land_flash = 0.0
        self._sp_age.fill(F32(9.0))
        self._sp_life.fill(F32(1.0))

        self._racers = [
            _JetskiRacer(
                key="gemma", display="GEMMA", s=11.0, x=-1.9, y=0.05, speed=24.8,
                pref_lat=-1.6, pace_phase=0.2, pace_freq=0.33, wake_tint=hex_rgb("#88e8ff"),
            ),
            _JetskiRacer(
                key="neon", display="NEON", s=13.2, x=2.0, y=0.05, speed=25.0,
                pref_lat=1.7, pace_phase=1.9, pace_freq=0.37, wake_tint=hex_rgb("#ff72e0"),
            ),
            _JetskiRacer(
                key="kimi", display="KIMI", s=16.5, x=-3.1, y=0.05, speed=24.6,
                pref_lat=-2.8, pace_phase=3.6, pace_freq=0.29, wake_tint=hex_rgb("#ffe894"),
            ),
            _JetskiRacer(
                key="dipsy", display="DIPSY", s=15.0, x=3.4, y=0.05, speed=24.5,
                pref_lat=2.9, pace_phase=5.1, pace_freq=0.31, wake_tint=hex_rgb("#74c8ff"),
            ),
        ]

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self) -> None:
        self._held = None

    def on_variant(self) -> None:
        self._held = None
        c = self._get_course()
        c.advance_to(self._s_anchor + 220.0)

    def resize(self, w: int, h: int) -> None:
        self._held = None

    def on_exit(self) -> None:
        self._held = None
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._cam = None
        self._courses.clear()

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 36 or self.h < 16:
            return None
        return (int(self.w * 0.24), int(self.h * 0.30), max(16, int(self.w * 0.52)), max(7, int(self.h * 0.54)))

    # -- particle emitter (zero allocations!) ------------------------------
    def _emit_spray(
        self,
        pos_l: tuple[float, float, float],
        vel: tuple[float, float, float],
        count: int,
        spread: float,
        life: float = 0.65,
        rad: float = 0.13,
        tint: int = 0,
    ) -> None:
        px, py, pz = pos_l
        vx, vy, vz = vel
        rng = self.rng
        for _ in range(count):
            i = self._sp_cur
            self._sp_cur = (i + 1) % _MAX_SPRAY
            self._sp_pos[i, 0] = F32(px + float(rng.uniform(-0.22, 0.22)))
            self._sp_pos[i, 1] = F32(py + float(rng.uniform(-0.04, 0.14)))
            self._sp_pos[i, 2] = F32(pz + float(rng.uniform(-0.22, 0.22)))
            self._sp_vel[i, 0] = F32(vx + float(rng.uniform(-spread, spread)))
            self._sp_vel[i, 1] = F32(vy + float(rng.uniform(0.0, spread * 0.85)))
            self._sp_vel[i, 2] = F32(vz + float(rng.uniform(-spread * 0.6, spread * 0.9)))
            self._sp_age[i] = F32(0.0)
            self._sp_life[i] = F32(life * float(rng.uniform(0.72, 1.28)))
            self._sp_rad[i] = F32(rad * float(rng.uniform(0.80, 1.32)))
            self._sp_tint[i] = U8(tint)

    # -- simulation update (true 3D wave buoyancy, buoy slalom & ramp tricks!) --
    def update(self, dt: float, telem=None) -> None:
        dt = max(0.0, min(float(dt), 0.10))
        self.t += dt
        if dt <= 1e-6:
            return

        vname = self.variants[self.variant % len(self.variants)]
        look = _LOOKS[vname]
        course = self._get_course()
        course.advance_to(self._s_anchor + 225.0)
        course.prune_behind(self._s_anchor - 34.0)

        if telem is None:
            energy, kick, snare, sub_env, is_drop = 0.50, 0.22, 0.18, 0.30, False
            kick_trig = False
        else:
            energy = float(np.clip(getattr(telem, "energy", 0.50), 0.0, 1.2))
            kick = float(np.clip(getattr(telem, "kick_env", 0.22), 0.0, 1.2))
            snare = float(np.clip(getattr(telem, "snare_env", 0.18), 0.0, 1.2))
            sub_env = float(np.clip(getattr(telem, "sub_env", 0.30), 0.0, 1.2))
            is_drop = bool(getattr(telem, "is_drop", False))
            kh = int(getattr(telem, "kick_hits", 0))
            kick_trig = kh > self._last_kick_hits and (kh - self._last_kick_hits) < 16
            self._last_kick_hits = kh

        # Audio-reactive wave chop amplitude!
        chop_tgt = look["chop_base"] * (0.86 + 0.24 * sub_env + 0.18 * energy + (0.14 if is_drop else 0.0))
        self._chop += (chop_tgt - self._chop) * min(1.0, dt * 2.4)

        # Musical drop spawns a fresh chevron jump ramp right ahead!
        self._drop_ramp_cd = max(0.0, self._drop_ramp_cd - dt)
        if is_drop and not self._last_drop and self._drop_ramp_cd <= 0.0 and self.t > 2.0:
            course.spawn_drop_ramp(self._s_anchor + 48.0)
            self._drop_ramp_cd = 12.0
            for r in self._racers:
                r.turbo_t = max(r.turbo_t, 1.6)
        self._last_drop = is_drop

        # Decay buoy pass flashes
        for b in course.buoys:
            if b.flash > 0.0:
                b.flash = max(0.0, b.flash - dt * 2.2)

        # Previous anchor for shifting existing local spray particles smoothly
        s_old = self._s_anchor
        x_old = self._x_anchor
        # Anchor tracks lead hero duo smoothly!
        lead_s = 0.5 * (self._racers[0].s + self._racers[1].s)
        cx_lead, _, _ = course.spine_at(lead_s)
        self._s_anchor = lead_s
        self._x_anchor = cx_lead

        shift_x = F32(x_old - self._x_anchor)
        shift_z = F32(self._s_anchor - s_old)

        # Advance spray particles in local frame
        alive = self._sp_age < self._sp_life
        if alive.any():
            self._sp_age[alive] += F32(dt)
            self._sp_pos[alive, 0] += self._sp_vel[alive, 0] * F32(dt) + shift_x
            self._sp_pos[alive, 1] += self._sp_vel[alive, 1] * F32(dt)
            self._sp_pos[alive, 2] += self._sp_vel[alive, 2] * F32(dt) + shift_z
            self._sp_vel[alive, 1] -= F32(9.2 * dt)
            self._sp_vel[alive, 0] *= F32(max(0.0, 1.0 - 1.6 * dt))
            self._sp_vel[alive, 2] *= F32(max(0.0, 1.0 - 1.4 * dt))

        wf = WaveField(self.t, self._chop, s_offset=self._s_anchor, x_offset=self._x_anchor)

        base_spd = 22.8 + 4.4 * energy + 1.8 * sub_env + (2.4 if is_drop else 0.0)
        hero = self._racers[0]
        mean_s = sum(r.s for r in self._racers) * 0.25

        # Update all 4 girls on their jetskis!
        for idx, r in enumerate(self._racers):
            r.turbo_t = max(0.0, r.turbo_t - dt)
            prev_s = r.s

            # Lively pack racing rhythm (keeps all 4 battling closely in view!)
            rhythm = math.sin(self.t * r.pace_freq + r.pace_phase) + 0.45 * math.cos(self.t * r.pace_freq * 1.68 + r.pace_phase)
            desired_spd = base_spd + 2.4 * rhythm + (3.6 if r.turbo_t > 0.0 else 0.0)
            # Gentle rubber-banding around pack mean so nobody drifts off-screen!
            ds_pack = r.s - mean_s
            if idx < 2:
                # Keep Gemma & Neon battling tightly in front/mid of pack
                desired_spd -= max(-5.5, min(5.5, (ds_pack - 0.6) * 1.1))
            else:
                # Keep Kimi & Dipsy fiercely contesting right around Gemma & Neon!
                desired_spd -= max(-6.5, min(6.5, (ds_pack + 0.8) * 1.05))
            r.speed += (desired_spd - r.speed) * min(1.0, dt * 4.2)
            r.speed = max(17.5, min(36.0, r.speed))
            r.s += r.speed * dt

            cx_r, cxd_r, curv_r = course.spine_at(r.s)

            # Look ahead for upcoming slalom buoy & floating chevron jump ramp!
            target_x = cx_r + r.pref_lat * 0.72 + 1.65 * math.sin(self.t * (0.58 + 0.09 * idx) + r.pace_phase)

            # 1. Slalom around upcoming Red (pass RIGHT, +x) & Yellow (pass LEFT, -x) buoys!
            near_buoy = None
            best_bd = 28.0
            for b in course.buoys:
                db = b.s - r.s
                if -1.5 < db < best_bd and abs(b.x - cx_r) < 6.5:
                    best_bd = db
                    near_buoy = b
            if near_buoy is not None:
                # Pass RIGHT (+x) of RED buoy, LEFT (-x) of YELLOW buoy!
                pass_x = near_buoy.x + (3.0 + 0.55 * idx if near_buoy.is_red else -(3.0 + 0.55 * idx))
                w_b = max(0.0, min(1.0, (28.0 - max(0.0, best_bd)) / 18.0))
                w_b = w_b * w_b * (3.0 - 2.0 * w_b)
                target_x = target_x * (1.0 - w_b * 0.85) + pass_x * (w_b * 0.85)

                # Trigger buoy flash + turbo pip on passing!
                if r.last_buoy_id != near_buoy.uid and prev_s <= near_buoy.s <= r.s + 0.5:
                    r.last_buoy_id = near_buoy.uid
                    correct_side = (r.x > near_buoy.x) if near_buoy.is_red else (r.x < near_buoy.x)
                    if correct_side:
                        near_buoy.flash = 1.0
                        r.turbo_t = max(r.turbo_t, 0.75)
                        if idx == 0:
                            self._power_pips = min(5, self._power_pips + 1)
                    elif idx == 0:
                        self._power_pips = max(1, self._power_pips - 1)

            # 2. Steer toward upcoming floating chevron jump ramp!
            up_ramp = None
            for rm in course.ramps:
                dr = rm.s_lip - r.s
                if -0.5 < dr < 34.0:
                    up_ramp = rm
                    break
            if up_ramp is not None and not r.airborne:
                dr = up_ramp.s_lip - r.s
                # 1-2 girls launch off each ramp while the other 2 carve on water below for crisp reference!
                jump_pair = (up_ramp.uid % 2)
                wants_ramp = (idx == jump_pair) or (idx == (2 + jump_pair))
                w_r = max(0.0, min(1.0, (34.0 - max(0.0, dr)) / 20.0))
                w_r = w_r * w_r * (3.0 - 2.0 * w_r)
                if wants_ramp:
                    lane_off = (-0.75 if idx < 2 else 0.75)
                    target_x = target_x * (1.0 - w_r) + (up_ramp.x + lane_off) * w_r
                else:
                    clear_x = up_ramp.x + (5.6 if (idx % 2 == 1) else -5.6)
                    target_x = target_x * (1.0 - w_r * 0.82) + clear_x * (w_r * 0.82)

            # 3. Clean hull-to-hull separation so the 4 girls never clip into each other!
            for j, other in enumerate(self._racers):
                if j == idx:
                    continue
                if abs(r.s - other.s) < 3.8:
                    dx_o = target_x - other.x
                    if abs(dx_o) < 2.65:
                        push = 1.0 if dx_o >= 0.0 else -1.0
                        target_x += (2.75 - abs(dx_o)) * push

            target_x = max(cx_r - 9.2, min(cx_r + 9.2, target_x))
            if not r.airborne:
                # Spring-damper lateral steering + course drift
                vx_goal = max(-10.5, min(10.5, (target_x - r.x) * 3.8 + cxd_r * r.speed))
                r.vx += (vx_goal - r.vx) * min(1.0, dt * 5.8)
            else:
                r.vx *= max(0.0, 1.0 - 0.55 * dt)
            r.x += r.vx * dt

            # Sample exact single-source-of-truth ocean height & slope at jetski position!
            xl = r.x - self._x_anchor
            zl = -(r.s - self._s_anchor)
            wh, dhx, dhz = wf.sample_scalar(xl, zl)

            # Check if riding on a floating chevron ramp deck!
            ramp_y, ramp_slope, on_ramp = course.ramp_surface_at(r.x, r.s, wf, self._s_anchor, self._x_anchor)

            # Launch into ballistic Wave Race 64 big air when leaving ramp lip!
            if (
                not r.airborne
                and on_ramp is not None
                and r.last_ramp_id != on_ramp.uid
                and prev_s <= on_ramp.s_lip <= r.s + 0.9
            ):
                r.airborne = True
                r.last_ramp_id = on_ramp.uid
                r.air_t = 0.0
                r.y = max(r.y, (ramp_y if ramp_y is not None else wh + 1.8))
                r.vy = 8.4 + 1.25 * energy + (0.95 if is_drop else 0.0)
                r.air_dur = max(0.95, (2.0 * r.vy) / 15.6)
                r.trick_dir = 1.0 if ((on_ramp.uid + idx) % 2 == 0) else -1.0
                pick = (on_ramp.uid + idx) % 4
                if pick == 0:
                    r.trick_kind = "barrel_roll"
                    r.trick_label = f"{r.display} BARREL ROLL!"
                elif pick == 1:
                    r.trick_kind = "backflip"
                    r.trick_label = f"{r.display} BACKFLIP!!"
                elif pick == 2:
                    r.trick_kind = "spin360"
                    r.trick_label = f"{r.display} 360° SPIN!"
                else:
                    r.trick_kind = "superman"
                    r.trick_label = f"{r.display} SUPERMAN AIR!"
                if idx < 2 or self._trick_banner_t <= 0.1:
                    self._trick_banner = r.trick_label
                    self._trick_banner_t = r.air_dur + 1.2
                # Ramp launch spray burst!
                tint_k = 1 if r.key == "neon" else (2 if r.key == "gemma" else 0)
                self._emit_spray((xl, r.y - 0.1, zl + 0.6), (r.vx * 0.20, 2.6, 3.2), 8, 1.4, life=0.48, rad=0.12, tint=tint_k if look["night"] else 0)

            if r.airborne:
                r.air_t += dt
                r.vy -= 15.6 * dt
                r.y += r.vy * dt
                # Crisp downward-falling water droplets shedding off hull in mid-air (never floating!)
                if r.air_t < r.air_dur * 0.70 and r.vy > -1.5:
                    self._emit_spray((xl, r.y - 0.18, zl + 0.90), (0.0, -0.85, 1.9), 1, 0.22, life=0.22, rad=0.055, tint=1 if look["night"] else 0)
                if r.y <= wh + 0.04 and r.air_t > 0.20:
                    # Dramatic Wave Race 64 Splashdown!!
                    r.y = wh + 0.02
                    r.vy = 0.0
                    r.air_h = 0.0
                    r.airborne = False
                    r.turbo_t = max(r.turbo_t, 1.45)
                    self._cam_shake = max(self._cam_shake, 0.42 if idx < 2 else 0.20)
                    if idx < 2:
                        self._trick_land_flash = 1.0
                        self._trick_banner_t = max(self._trick_banner_t, 1.1)
                    # Towering crisp whitewater splashdown eruption!
                    self._emit_spray((xl, wh + 0.08, zl), (0.0, 4.8, 1.4), 18, 3.4, life=0.68, rad=0.16, tint=0)
                    if look["night"]:
                        self._emit_spray((xl, wh + 0.12, zl), (0.0, 3.4, 1.2), 6, 2.6, life=0.55, rad=0.13, tint=1 if idx % 2 else 2)
                else:
                    r.air_h = max(0.0, r.y - wh)
            else:
                if ramp_y is not None:
                    r.y = ramp_y
                    r.air_h = max(0.0, ramp_y - wh)
                else:
                    # Exact buoyancy hugging the 3D wave heightfield (zero floating hulls!)
                    r.y += (wh + 0.03 - r.y) * min(1.0, dt * 16.0)
                    r.air_h = 0.0

            # Compute expressive 3D hull orientation (yaw, pitch, roll)!
            lat_rel = r.vx - cxd_r * r.speed
            # Travel along -Z means yaw = pi + atan2(vx, speed)
            base_yaw = math.pi + math.atan2(r.vx, max(r.speed, 6.0))
            # Wave slope along -Z travel direction is `-dhz`; negative pitch tilts bow (+Z local) UP!
            wave_pitch = -math.atan(max(-0.55, min(0.55, -dhz))) - 0.085 - (0.06 if r.turbo_t > 0.0 else 0.0)
            if ramp_y is not None:
                wave_pitch = -math.atan(ramp_slope) - 0.06
            # Wave cross-slope + athletic deep slalom carve banking!
            carve_bank = float(np.clip(lat_rel * 0.072 + curv_r * 14.0, -0.62, 0.62))
            wave_roll = math.atan(max(-0.45, min(0.45, dhx))) * 0.55 + carve_bank

            if r.airborne:
                q = min(1.0, r.air_t / max(r.air_dur, 0.4))
                # Concentrate spin/flip near apex (`q in [0.16..0.84]`) so ascent & landing look crisp!
                qf = max(0.0, min(1.0, (q - 0.14) / 0.72))
                q_e = qf * qf * (3.0 - 2.0 * qf)
                tweak = math.sin(q * math.pi)
                if r.trick_kind == "barrel_roll":
                    r.yaw = base_yaw
                    r.pitch = -0.28 * tweak
                    r.roll = r.trick_dir * math.tau * q_e
                    r.standing = 0.0
                elif r.trick_kind == "backflip":
                    r.yaw = base_yaw
                    r.pitch = -0.22 * tweak - math.tau * q_e
                    r.roll = 0.12 * tweak * r.trick_dir
                    r.standing = 0.0
                elif r.trick_kind == "spin360":
                    r.yaw = base_yaw + r.trick_dir * math.tau * q_e
                    r.pitch = -0.26 * tweak
                    r.roll = 0.24 * tweak * r.trick_dir
                    r.standing = 0.3
                else:
                    # Superman / Stand-up Wave Race air!
                    r.yaw = base_yaw + 0.18 * tweak * r.trick_dir
                    r.pitch = -0.36 * tweak
                    r.roll = 0.18 * math.sin(q * math.tau)
                    r.standing = 1.0
                r.hair_sway = 0.65 * r.trick_dir * tweak
            else:
                r.yaw += (base_yaw - r.yaw) * min(1.0, dt * 10.0)
                r.pitch += (wave_pitch - r.pitch) * min(1.0, dt * 11.0)
                r.roll += (wave_roll - r.roll) * min(1.0, dt * 9.5)
                r.hair_sway += (float(np.clip(-lat_rel * 0.08 + 0.16 * math.sin(self.t * 5.2 + idx), -0.65, 0.65)) - r.hair_sway) * min(1.0, dt * 8.0)
                # Dynamically stand up in footwells over steep crests & chop!
                want_stand = 1.0 if (dhz < -0.14 or (r.turbo_t > 0.4 and abs(carve_bank) < 0.22)) else 0.0
                r.standing += (want_stand - r.standing) * min(1.0, dt * 5.0)

            carve_mag = min(1.0, abs(carve_bank) / 0.35)
            grounded = 0.0 if (r.airborne or ramp_y is not None) else 1.0
            r.push_wake(r.s, r.x, grounded, carve_mag)

            # Emit crisp arching stern rooster-tail jet spray & carve side-fan spray!
            if grounded > 0.5:
                R_h = _rot_ypr(r.yaw, r.pitch, r.roll)
                stern = (
                    xl + float(R_h[0, 2]) * (-1.24),
                    max(wh + 0.04, r.y + float(R_h[1, 2]) * (-1.24) + 0.14),
                    zl + float(R_h[2, 2]) * (-1.24),
                )
                n_jet = 1 + (1 if (r.turbo_t > 0.0 or kick_trig or snare > 0.52) else 0)
                jet_up = 2.05 + 0.90 * energy + (0.95 if r.turbo_t > 0.0 else 0.0) + 0.50 * kick
                sp_tint = (1 if r.key == "neon" else (2 if r.key == "gemma" else (3 if r.key == "kimi" else 0))) if look["night"] else 0
                self._emit_spray(
                    stern,
                    (-lat_rel * 0.16, jet_up, 2.8 + 1.1 * energy),
                    n_jet,
                    spread=0.45 + 0.25 * carve_mag,
                    life=0.34 + 0.10 * energy,
                    rad=0.082 + 0.024 * (1.0 if r.turbo_t > 0.0 else 0.0),
                    tint=sp_tint if (look["night"] and (r.turbo_t > 0.0 or kick > 0.45)) else 0,
                )
                # Dramatic Wave Race 64 side-carve water fan!
                if carve_mag > 0.36:
                    out_s = -1.0 if carve_bank > 0.0 else 1.0
                    self._emit_spray(
                        (xl + out_s * 0.52, wh + 0.06, zl + 0.22),
                        (out_s * (2.6 + 2.2 * carve_mag), 1.3 + 1.1 * carve_mag, 1.4),
                        1,
                        spread=0.48,
                        life=0.32,
                        rad=0.085,
                        tint=0,
                    )

        # Update HUD rankings & lap counter
        self._place = 1 + sum(1 for r in self._racers[1:] if r.s > hero.s + 0.15)
        self._lap = (int(hero.s / 240.0) % 3) + 1

        # Smooth camera cycling + air lift & shake decay
        self._cam_timer += dt
        if self._cam_timer >= _CAM_DURATION:
            self._cam_timer -= _CAM_DURATION
            self._cam_idx = (self._cam_idx + 1) % len(_CAM_MODES)
            self._held = None
            self._cam_pos_sm = None
            self._cam_tgt_sm = None

        max_air = max(r.air_h for r in self._racers[:2])
        self._cam_air_lift += (min(1.0, max_air / 3.0) - self._cam_air_lift) * min(1.0, dt * 6.0)
        self._cam_shake = max(0.0, self._cam_shake - dt * 3.2)
        if self._trick_banner_t > 0.0:
            self._trick_banner_t = max(0.0, self._trick_banner_t - dt)
        if self._trick_land_flash > 0.0:
            self._trick_land_flash = max(0.0, self._trick_land_flash - dt * 1.4)

        roll_tgt = float(np.clip(hero.roll * 0.16, -0.11, 0.11)) if _CAM_MODES[self._cam_idx] == "chase" else 0.0
        self._cam_roll += (roll_tgt - self._cam_roll) * min(1.0, dt * 5.0)

    # -- cinematic multi-camera setup --------------------------------------
    def _setup_camera(self, W: int, H: int, wf: WaveField, telem) -> Camera3D:
        mode = _CAM_MODES[self._cam_idx]
        hero = self._racers[0]
        rival = self._racers[1]
        hx = hero.x - self._x_anchor
        hz = -(hero.s - self._s_anchor)
        rx = rival.x - self._x_anchor
        rz = -(rival.s - self._s_anchor)
        mid_x = 0.55 * hx + 0.45 * rx
        mid_z = 0.55 * hz + 0.45 * rz
        # Track BOTH frontmost (`head_z`) and backmost (`tail_z`) racers so camera never clips the pack!
        head_z = min(-(r.s - self._s_anchor) for r in self._racers)
        tail_z = max(-(r.s - self._s_anchor) for r in self._racers)

        energy = float(getattr(telem, "energy", 0.50)) if telem else 0.50
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        air_r = hero if hero.air_h >= rival.air_h else rival
        air_h = air_r.air_h
        shake = self._cam_shake * 0.09 * math.sin(self.t * 46.0)
        visit_side = 1.0 if ((int(self.t / _CAM_DURATION) % 2) == 0) else -1.0

        # Automatic dynamic big-air framing if a lead girl launches high off a ramp!
        # Stays on the same Z-side as the active camera mode so we never whip through the pack!
        if air_h > 0.45 and mode != "harbor_sweep":
            ax = air_r.x - self._x_anchor
            az = -(air_r.s - self._s_anchor)
            if mode == "skim_carve":
                cpos = v3(
                    ax + visit_side * 7.8,
                    max(2.60, wf.max_h + 1.38) + shake,
                    min(az - 8.6, head_z - 5.6),
                )
                ctgt = v3(ax, max(1.15, air_r.y * 0.72 + 0.55), az + 1.6)
            else:
                side = visit_side if self._cam_pos_sm is None else (1.0 if float(self._cam_pos_sm[0]) >= ax else -1.0)
                cpos = v3(
                    ax + side * 7.8,
                    max(2.60, wf.max_h + 1.38) + shake,
                    max(az + 9.6, tail_z + 5.8),
                )
                ctgt = v3(ax, max(1.15, air_r.y * 0.72 + 0.55), az - 2.0)
            fov = 58.0 + 4.5 * self._cam_air_lift
        elif mode == "chase":
            # Classic Wave Race 64 close action chase framing ALL 4 girls + full Kelvin V-wakes!
            cpos = v3(mid_x * 0.55, 3.25 + 0.40 * self._cam_air_lift + shake, max(mid_z + 9.8, tail_z + 5.8))
            ctgt = v3(mid_x * 0.42, 0.92 + 0.65 * air_h, mid_z - 15.0)
            fov = 60.0 + 5.0 * energy + (3.5 if (hero.turbo_t > 0.0 or is_drop) else 0.0)
        elif mode == "skim_carve":
            # Diagonal 3/4 FRONT-SIDE water-skim shot (fans all 4 girls out cleanly with faces & bows visible!)
            cpos = v3(mid_x + visit_side * 7.6, 2.42 + shake, min(mid_z - 8.4, head_z - 5.6))
            ctgt = v3(mid_x - visit_side * 0.4, 0.88 + 0.45 * air_h, mid_z + 1.8)
            fov = 55.0 + 3.0 * energy
        elif mode == "ramp_hero":
            # Dynamic low quarter-angle framing the whole pack slicing swells & hitting ramps!
            cpos = v3(mid_x + visit_side * (6.6 + 1.2 * math.sin(self.t * 0.55)), 2.80 + shake, max(mid_z + 9.4, tail_z + 5.8))
            ctgt = v3(mid_x * 0.35, 0.98 + 0.70 * air_h, mid_z - 11.5)
            fov = 58.0 + 4.0 * energy
        else:
            # Scenic marine harbor sweep gliding around the 4-racer pack & V-wakes!
            ang = -0.82 + 1.64 * (0.5 + 0.5 * math.sin(self.t * 0.32))
            rad = 13.2
            cpos = v3(mid_x + math.sin(ang) * rad, 5.15 + 0.70 * math.cos(self.t * 0.45), mid_z + math.cos(ang) * rad)
            ctgt = v3(mid_x * 0.4, 0.82 + 0.40 * air_h, mid_z - 4.5)
            fov = 56.0

        # Ensure camera never dips below conservative wave crest height + 0.68m!
        min_cam_y = float(wf.max_h + 0.68)
        cpos[1] = F32(max(float(cpos[1]), min_cam_y))

        # Clean cinematic hard-cut whenever camera jumps across the pack or >9.5m (never flies through racers!)
        need_cut = self._cam_pos_sm is None
        if not need_cut:
            dx_j = float(cpos[0] - self._cam_pos_sm[0])
            dy_j = float(cpos[1] - self._cam_pos_sm[1])
            dz_j = float(cpos[2] - self._cam_pos_sm[2])
            if abs(dz_j) > 7.5 or (dx_j * dx_j + dy_j * dy_j + dz_j * dz_j) > (9.5 * 9.5):
                need_cut = True

        if need_cut:
            self._cam_pos_sm = cpos.copy()
            self._cam_tgt_sm = ctgt.copy()
            self._held = None
        else:
            # Smooth critically-damped tracking (instant enough for action, zero jitter!)
            a_cam = F32(0.28)
            self._cam_pos_sm = self._cam_pos_sm + (cpos - self._cam_pos_sm) * a_cam
            self._cam_tgt_sm = self._cam_tgt_sm + (ctgt - self._cam_tgt_sm) * F32(0.32)

        # Active per-frame clearance guard: keep camera >= 4.6m from EVERY racer hull & head!
        min_clr = 4.65
        min_clr2 = min_clr * min_clr
        cx_s, cy_s, cz_s = float(self._cam_pos_sm[0]), float(self._cam_pos_sm[1]), float(self._cam_pos_sm[2])
        for _ in range(2):
            pushed = False
            for r in self._racers:
                rx_i = r.x - self._x_anchor
                ry_i = r.y + 0.90
                rz_i = -(r.s - self._s_anchor)
                dx_c = cx_s - rx_i
                dy_c = cy_s - ry_i
                dz_c = cz_s - rz_i
                d2 = dx_c * dx_c + dy_c * dy_c + dz_c * dz_c
                if d2 < min_clr2:
                    d = math.sqrt(max(d2, 1e-4))
                    if d < 0.05:
                        dx_c, dy_c, dz_c, d = visit_side, 0.4, (1.0 if mode != "skim_carve" else -1.0), 1.45
                    sc_p = (min_clr + 0.10) / d
                    cx_s = rx_i + dx_c * sc_p
                    cy_s = max(min_cam_y, ry_i + dy_c * sc_p)
                    cz_s = rz_i + dz_c * sc_p
                    pushed = True
            if not pushed:
                break
        self._cam_pos_sm[0] = F32(cx_s)
        self._cam_pos_sm[1] = F32(max(cy_s, min_cam_y))
        self._cam_pos_sm[2] = F32(cz_s)

        if self._cam is None:
            self._cam = Camera3D(
                pos=self._cam_pos_sm, target=self._cam_tgt_sm,
                fov_deg=fov, roll=self._cam_roll, W=W, H=H, near=0.25,
            )
        else:
            self._cam.update(
                pos=self._cam_pos_sm, target=self._cam_tgt_sm,
                fov_deg=fov, roll=self._cam_roll, W=W, H=H,
            )
        return self._cam

    # -- ultra-fast 3D Stokes ocean heightfield + Kelvin V-wakes & shadows --
    def _render_water(self, fb: FrameBuffer3D, cam: Camera3D, wf: WaveField, look: dict, telem) -> None:
        H, W = fb.H, fb.W
        ux, uy, uz = cam.unnorm_rays()
        dx_f = ux.ravel()
        dy_f = uy.ravel()
        dz_f = uz.ravel()

        cam_x = F32(cam._px)
        cam_y = F32(cam._py)
        cam_z = F32(cam._pz)
        h_max = F32(wf.max_h + 0.04)
        t_far = F32(178.0)

        # Only downward-pointing rays that reach the wave slab within `t_far` can hit water!
        cand_m = dy_f < F32(-0.0022)
        if not cand_m.any():
            return
        c_idx = np.flatnonzero(cand_m)
        dy_c = dy_f[c_idx]
        t_mean = -cam_y / dy_c
        t_ent = np.maximum(F32(0.25), (h_max - cam_y) / dy_c)
        in_r = t_ent < t_far
        if not in_r.any():
            return
        if not in_r.all():
            ir = np.flatnonzero(in_r)
            c_idx = c_idx[ir]
            dy_c = dy_c[ir]
            t_mean = t_mean[ir]
            t_ent = t_ent[ir]

        dx_c = dx_f[c_idx]
        dz_c = dz_f[c_idx]

        # Split near/mid swells (exact 3D crest intersection!) vs far horizon sea (1-shot smooth!)
        near_m = t_mean < F32(66.0)
        th = np.empty_like(t_mean)

        if near_m.any():
            ni = np.flatnonzero(near_m)
            dx_n, dy_n, dz_n = dx_c[ni], dy_c[ni], dz_c[ni]
            t0 = t_ent[ni]
            t1 = np.minimum(F32(86.0), (-h_max - cam_y) / dy_n)
            # Smooth amplitude envelope matching exact far transition
            att_n = np.clip((t_far - t_mean[ni]) * F32(1.0 / 128.0), F32(0.0), F32(1.0))

            # 5-step slab march across [t0, t1] -> catches FIRST wave crest crossing cleanly!
            n_st = 5
            dt_s = (t1 - t0) * F32(1.0 / (n_st - 1))
            t_prev = t0
            f_prev = (cam_y + t_prev * dy_n) - wf.eval_height_vec(cam_x + t_prev * dx_n, cam_z + t_prev * dz_n, att_n)
            hit_done = f_prev <= F32(0.0)
            t_lo = t_prev.copy()
            t_hi = t1.copy()
            f_lo = f_prev.copy()
            f_hi = np.full_like(f_prev, F32(-1.0))

            for k in range(1, n_st):
                still = ~hit_done
                if not still.any():
                    break
                si = np.flatnonzero(still)
                tk = t0[si] + dt_s[si] * F32(k)
                fk = (cam_y + tk * dy_n[si]) - wf.eval_height_vec(
                    cam_x + tk * dx_n[si], cam_z + tk * dz_n[si], att_n[si]
                )
                crossed = fk <= F32(0.0)
                if crossed.any():
                    ci = si[crossed]
                    t_lo[ci] = t_prev[ci]
                    t_hi[ci] = tk[crossed]
                    f_lo[ci] = f_prev[ci]
                    f_hi[ci] = fk[crossed]
                    hit_done[ci] = True
                nc = ~crossed
                if nc.any():
                    ni2 = si[nc]
                    t_prev[ni2] = tk[nc]
                    f_prev[ni2] = fk[nc]

            # 1 linear secant + 1 bisection refinement -> crisp sub-2cm 3D wave crests!
            denom = np.maximum(f_lo - f_hi, F32(1e-4))
            frac = np.clip(f_lo / denom, F32(0.05), F32(0.95))
            t_mid = np.where(hit_done, t_lo + (t_hi - t_lo) * frac, t_mean[ni])
            fm = (cam_y + t_mid * dy_n) - wf.eval_height_vec(cam_x + t_mid * dx_n, cam_z + t_mid * dz_n, att_n)
            below_m = fm <= F32(0.0)
            t_hi = np.where(below_m, t_mid, t_hi)
            t_lo = np.where(below_m, t_lo, t_mid)
            t_ref = np.where(hit_done, (t_lo + t_hi) * F32(0.5), t_mean[ni])
            th[ni] = np.clip(t_ref, F32(0.25), t_far)

        far_m = ~near_m
        if far_m.any():
            fi = np.flatnonzero(far_m)
            tm_f = np.minimum(t_mean[fi], t_far)
            att_f = np.clip((t_far - tm_f) * F32(1.0 / 128.0), F32(0.0), F32(1.0))
            att_f = att_f * att_f
            hf = wf.eval_height_vec(cam_x + tm_f * dx_c[fi], cam_z + tm_f * dz_c[fi], att_f)
            th[fi] = np.clip((hf - cam_y) / dy_c[fi], F32(0.25), t_far)

        # World coordinates & exact analytic normals on all water pixels
        wx = cam_x + th * dx_c
        wz = cam_z + th * dz_c
        att_all = np.clip((t_far - th) * F32(1.0 / 128.0), F32(0.0), F32(1.0))
        att_all = np.where(th > F32(66.0), att_all * att_all, att_all)
        wh, nx, ny, nz, crest_raw = wf.eval_height_and_normals_vec(wx, wz, att_all)

        # Unit view vector toward camera: V = -ray / |ray|
        inv_rl = F32(1.0) / np.sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c)
        vx = -dx_c * inv_rl
        vy = -dy_c * inv_rl
        vz = -dz_c * inv_rl

        f0 = F32(0.0)
        f1 = F32(1.0)
        ndv = np.clip(nx * vx + ny * vy + nz * vz, f0, f1)
        omv = f1 - ndv
        omv2 = omv * omv
        # Capped Schlick Fresnel (<= 0.56) preserves deep sculpted wave trough/crest contrast!
        fres = F32(0.05) + F32(0.51) * (omv2 * omv2)

        # Sun / moon directional diffuse & vivid backlit translucent wave crests!
        sdir = look["sun_dir"]
        sx_d, sy_d, sz_d = F32(sdir[0]), F32(sdir[1]), F32(sdir[2])
        ndl = np.clip(nx * sx_d + ny * sy_d + nz * sz_d, f0, f1)
        # Slope-contrast modulation makes every swell front/back pop crisply in blocks AND ASCII!
        slope_sh = F32(0.60) + F32(0.58) * ndl + F32(0.32) * np.clip(nz * F32(0.8) + nx * F32(0.4), F32(-0.5), F32(0.6))

        h_norm = np.clip((wh / F32(max(wf.max_h, 0.25))) * F32(0.58) + F32(0.50), f0, f1)
        # Deep trough -> vibrant mid sea -> luminous translucent emerald/turquoise crest!
        w_deep = look["water_deep"]
        w_mid = look["water_mid"]
        w_crest = look["water_crest"]
        t_lo_w = np.clip(h_norm * F32(1.55), f0, f1)
        t_hi_w = np.clip((h_norm - F32(0.48)) * F32(2.45), f0, f1)
        base_w = (w_deep + (w_mid - w_deep) * t_lo_w[:, None]) * slope_sh[:, None]
        sub_k = t_hi_w * (F32(0.52) + F32(0.48) * ndl)
        base_w = base_w + (w_crest - base_w) * sub_k[:, None]

        # Fresnel sky reflection modulated by wave slope
        refl = look["water_refl"] * (F32(0.62) + F32(0.48) * ndl)[:, None]
        col = base_w * (f1 - fres[:, None]) + refl * fres[:, None]

        # Sparkling Wave Race 64 sun/moon specular glitter (tight & broken by wave ripples!)
        hx_v = vx + sx_d
        hy_v = vy + sy_d
        hz_v = vz + sz_d
        inv_hl = f1 / np.maximum(np.sqrt(hx_v * hx_v + hy_v * hy_v + hz_v * hz_v), F32(1e-5))
        ndh = np.clip((nx * hx_v + ny * hy_v + nz * hz_v) * inv_hl, f0, f1)
        s2 = ndh * ndh
        s4 = s2 * s2
        s8 = s4 * s4
        s16 = s8 * s8
        s32 = s16 * s16
        s64 = s32 * s32
        spark_rip = F32(0.55) + F32(0.45) * np.sin(wx * F32(1.9) + wz * F32(2.6) - F32(self.t * 6.0))
        is_sunset = look["label"] == "SUNSET BAY"
        spec_glint = (s64 * F32(1.45 if is_sunset else 0.92) + s16 * F32(0.18 if is_sunset else 0.08)) * spark_rip
        col += look["spec_col"] * (spec_glint * np.clip(f1 - th * F32(0.0046), F32(0.14), f1))[:, None]

        # Twilight City: Shimmering vertical neon skyline reflections rippling across choppy dark swells!
        if look["night"]:
            energy = float(getattr(telem, "energy", 0.5)) if telem else 0.5
            side_w = np.clip((np.abs(wx) - F32(4.0)) * F32(0.055), f0, f1) * np.exp(-th * F32(0.011))
            w_dist = wx * F32(0.32) + nx * F32(7.5)
            rip_z = F32(0.5) + F32(0.5) * np.sin(wz * F32(0.75) + nz * F32(8.0) + F32(self.t * 3.8))
            b_cyn = np.maximum(f0, np.sin(w_dist * F32(1.4) + F32(0.3))) ** 2
            b_pnk = np.maximum(f0, np.cos(w_dist * F32(1.1) - F32(0.8))) ** 2
            b_gld = np.maximum(f0, np.sin(w_dist * F32(2.3) + F32(1.7))) ** 2
            neon_gain = side_w * rip_z * F32(0.40 + 0.24 * energy)
            col += (
                _C_NEON_CYN * (neon_gain * b_cyn)[:, None]
                + _C_NEON_PNK * (neon_gain * b_pnk * F32(0.88))[:, None]
                + _C_NEON_GLD * (neon_gain * b_gld * F32(0.62))[:, None]
            )

        # Crisp whitecap foam lace along steep rolling wave crest ridges!
        mat_arr = np.full(len(c_idx), U8(MAT_WATER), U8)
        lace = F32(0.60) + F32(0.40) * np.sin(wx * F32(1.3) - wz * F32(1.1) + F32(self.t * 2.5))
        foam_k = np.clip(crest_raw * F32(1.45) * (F32(0.35) + (f1 - ny) * F32(4.2)) * lace, f0, F32(0.82))
        if (foam_k > F32(0.04)).any():
            fi_m = np.flatnonzero(foam_k > F32(0.04))
            fk = foam_k[fi_m]
            col[fi_m] = col[fi_m] * (f1 - fk)[:, None] + look["foam_col"] * fk[:, None]
            hi_fm = fk > F32(0.42)
            if hi_fm.any():
                mat_arr[fi_m[hi_fm]] = U8(MAT_SNOW)

        # Localized Kelvin V-shaped foam wakes & grounded hull shadows for all 4 jetskis!
        wake_base = look["wake_col"]
        sh_col = look["shadow_col"]
        is_night = look["night"]
        sh_dx = F32(-sdir[0] * 0.45)
        sh_dz = F32(-sdir[2] * 0.45)

        for r in self._racers:
            # 1. Grounded hull shadow on the water (softens & offsets cleanly during ramp big-air!)
            rx_l = F32(r.x - self._x_anchor) + sh_dx * F32(r.air_h)
            rz_l = F32(-(r.s - self._s_anchor)) + sh_dz * F32(r.air_h)
            rad_x = F32(0.78 + 0.14 * r.air_h)
            rad_z = F32(1.48 + 0.18 * r.air_h)
            in_sh = (np.abs(wx - rx_l) < rad_x * F32(1.7)) & (np.abs(wz - rz_l) < rad_z * F32(1.7))
            if in_sh.any():
                si = np.flatnonzero(in_sh)
                el2 = ((wx[si] - rx_l) / rad_x) ** 2 + ((wz[si] - rz_l) / rad_z) ** 2
                nh = el2 < F32(2.6)
                if nh.any():
                    s2_i = si[nh]
                    sh_a = np.exp(-el2[nh] * F32(1.25)) * F32(0.72 / (1.0 + 0.18 * r.air_h))
                    col[s2_i] += (sh_col - col[s2_i]) * sh_a[:, None]

            # 2. Crisp Kelvin V-shaped trailing whitewater wake hugging the 3D wave surface!
            wk = r.ordered_wake(self._s_anchor, self._x_anchor)
            if wk is None:
                continue
            z_asc, x_tr, g_tr, c_tr = wk
            z_min, z_max = float(z_asc[0]), float(z_asc[-1])
            if z_max - z_min < 0.6:
                continue
            x_min, x_max = float(x_tr.min()) - 4.0, float(x_tr.max()) + 4.0
            in_wk = (wz >= F32(z_min)) & (wz <= F32(z_max)) & (wx >= F32(x_min)) & (wx <= F32(x_max)) & (th < F32(105.0))
            if not in_wk.any():
                continue
            wi = np.flatnonzero(in_wk)
            wz_t = wz[wi]
            x_c = np.interp(wz_t, z_asc, x_tr).astype(F32)
            g_c = np.interp(wz_t, z_asc, g_tr).astype(F32)
            c_c = np.interp(wz_t, z_asc, c_tr).astype(F32)

            age = np.clip((wz_t - F32(z_min)) * F32(1.0 / max(z_max - z_min, 1.0)), f0, f1)
            fade = (f1 - age) * (f1 - age * F32(0.35)) * g_c
            dx_w = np.abs(wx[wi] - x_c)

            # Bold diverging Kelvin V-arms (`arm_w` fans cleanly from 0.44m at stern -> 3.2m at tail!)
            arm_w = F32(0.44) + age * F32(2.75)
            d_arm = (dx_w - arm_w) * F32(3.1 - 0.9 * age)
            v_arms = np.exp(-(d_arm * d_arm)) * fade * (F32(0.92) + F32(0.28) * c_c)
            # Frothy center jetwash ribbon directly behind stern nozzle
            d_cen = dx_w / (F32(0.34) + age * F32(0.58))
            jetwash = np.exp(-(d_cen * d_cen)) * fade * F32(0.84)
            # Crisp foamy wake ripples
            turb = F32(0.78) + F32(0.22) * np.sin(wz_t * F32(4.2) + dx_w * F32(4.8) - F32(self.t * 15.0))
            wk_a = np.clip(np.maximum(v_arms, jetwash) * turb, f0, F32(0.96))

            if (wk_a > F32(0.04)).any():
                wcol = (wake_base * F32(0.54) + r.wake_tint * F32(0.46)) if is_night else wake_base
                col[wi] = col[wi] * (f1 - wk_a)[:, None] + wcol * wk_a[:, None]
                bright_wk = wk_a > F32(0.38)
                if bright_wk.any():
                    mat_arr[wi[bright_wk]] = U8(MAT_GLOW if is_night else MAT_SNOW)

        # Seamless horizon fog melt into `look["sky_hor"]` (ZERO horizon seam!)
        tn = np.clip((th - F32(24.0)) * F32(1.0 / 128.0), f0, F32(2.2))
        fog_t = f1 - np.exp(-(tn * np.sqrt(tn) * F32(1.35)))
        far_edge = np.clip((th - F32(138.0)) * F32(1.0 / 38.0), f0, f1)
        fog_t = np.maximum(fog_t, far_edge * far_edge)
        # Blend smoothly toward exact sky horizon color `sky_hor` right at the horizon rim!
        h_fog = look["fog"] * (f1 - far_edge)[:, None] + look["sky_hor"] * far_edge[:, None]
        col += (h_fog - col) * fog_t[:, None]

        fb.rgb.reshape(-1, 3)[c_idx] = col
        fb.zbuf.reshape(-1)[c_idx] = th
        fb.matbuf.reshape(-1)[c_idx] = mat_arr

    # -- masked sky, sun/moon, clouds/stars, distant marine horizon & gulls --
    def _render_sky(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, telem, sky_mask: np.ndarray) -> None:
        sy_i, sx_i = np.nonzero(sky_mask)
        if len(sy_i) == 0:
            return
        rx_f, ry_f, rz_f = cam.ray_dirs()
        rx = rx_f[sy_i, sx_i]
        ry = ry_f[sy_i, sx_i]
        rz = rz_f[sy_i, sx_i]
        energy = float(getattr(telem, "energy", 0.50)) if telem else 0.50
        kick = float(getattr(telem, "kick_env", 0.20)) if telem else 0.20

        f0, f1 = F32(0.0), F32(1.0)
        up_t = np.clip(ry * F32(2.15), f0, f1)
        hor = look["sky_hor"]
        mid = look["sky_mid"]
        zen = look["sky_zen"]

        hi = up_t >= F32(0.45)
        out = np.empty((len(ry), 3), F32)
        lo = ~hi
        if lo.any():
            u_lo = (up_t[lo] * F32(1.0 / 0.45))[:, None]
            out[lo] = hor + (mid - hor) * u_lo
        if hi.any():
            u_hi = ((up_t[hi] - F32(0.45)) * F32(1.0 / 0.55))[:, None]
            out[hi] = mid + (zen - mid) * u_hi

        # Sun / moon disc + glowing atmospheric halo
        sdir = look["sun_dir"]
        sd = np.clip(rx * F32(sdir[0]) + ry * F32(sdir[1]) + rz * F32(sdir[2]), F32(-1.0), f1)
        s_ang = np.arccos(sd)
        halo_w = F32(3.1) if look["label"] == "SUNSET BAY" else F32(4.2)
        halo = np.exp(-np.square(s_ang * halo_w)) * F32(0.58 + 0.14 * energy)
        out += look["sun_halo"] * halo[:, None]

        disc_r = F32(0.085) if look["label"] == "SUNSET BAY" else F32(0.056)
        disc_a = np.clip((disc_r - s_ang) * F32(85.0), f0, f1) * (ry > F32(-0.01))
        if (disc_a > F32(0.01)).any():
            out = out * (f1 - disc_a)[:, None] + look["sun_col"] * (disc_a * F32(1.18))[:, None]

        # Volumetric billowing cumulus clouds (day/sunset) or moody night clouds + neon horizon glow!
        c_m = ry > F32(0.04)
        if c_m.any():
            ci = np.flatnonzero(c_m)
            ryc = ry[ci]
            inv_y = F32(1.0) / np.maximum(ryc + F32(0.14), F32(0.14))
            cu = rx[ci] * inv_y * F32(10.5) + F32(self.t * 0.14)
            cv = rz[ci] * inv_y * F32(10.5) - F32(self._s_anchor * 0.008)
            n1 = _sample_cloud_bilinear(cu, cv)
            n2 = _sample_cloud_bilinear(cu * F32(2.1) + F32(17.0), cv * F32(2.1) - F32(11.0))
            puff = np.clip((n1 * F32(0.68) + n2 * F32(0.32) - F32(0.48)) * F32(3.1), f0, f1)
            band = np.clip((ryc - F32(0.04)) * F32(5.5), f0, f1) * np.clip((F32(0.72) - ryc) * F32(2.8), f0, f1)
            ca = puff * band * F32(0.76 if not look["night"] else 0.34)
            if (ca > F32(0.01)).any():
                sun_k = np.clip(sd[ci] * F32(0.5) + F32(0.5), f0, f1)[:, None]
                ccol = look["cloud_lo"] + (look["cloud_hi"] - look["cloud_lo"]) * sun_k
                out[ci] = out[ci] * (f1 - ca)[:, None] + ccol * ca[:, None]

        # Distant marine horizon island / coastal headland / city skyline silhouette band!
        az = np.arctan2(rx, rz)
        if look["night"]:
            # Stepped distant neon city silhouette along the far bay horizon
            b_idx = np.floor(az * F32(26.0)).astype(I32)
            bh = ((b_idx * I32(1103515245) + I32(12345)) & I32(0xFF)).astype(F32) * F32(1.0 / 255.0)
            ridge_h = F32(0.012) + F32(0.056) * (bh * bh)
            in_r = (ry >= F32(-0.004)) & (ry < ridge_h)
            if in_r.any():
                ri = np.flatnonzero(in_r)
                out[ri] = look["ridge_col"]
                # Distant glowing skyscraper pixel lights on horizon skyline!
                win_h = (((np.floor(az[ri] * F32(95.0)).astype(I32) * I32(73856093)) ^ (np.floor(ry[ri] * F32(220.0)).astype(I32) * I32(19349663))) & I32(31))
                lit_w = (win_h < I32(3)) & (ry[ri] > F32(0.004))
                if lit_w.any():
                    lwi = ri[lit_w]
                    wcode = win_h[lit_w]
                    wcol = np.where((wcode == 0)[:, None], _C_NEON_CYN, np.where((wcode == 1)[:, None], _C_NEON_PNK, _C_NEON_GLD))
                    out[lwi] = wcol * F32(0.75)
        else:
            ridge_h = (
                F32(0.022)
                + F32(0.038) * np.maximum(f0, np.sin(az * F32(3.5) + F32(0.7))) ** 2
                + F32(0.018) * np.maximum(f0, np.cos(az * F32(7.0) - F32(1.2)))
            )
            in_r = (ry >= F32(-0.004)) & (ry < ridge_h)
            if in_r.any():
                ri = np.flatnonzero(in_r)
                out[ri] = look["ridge_col"] * F32(0.55) + hor * F32(0.45)

        fb.rgb[sy_i, sx_i] = out

        # Twinkling night starfield in Twilight City
        if look["night"]:
            stamper = fb.get_stamper()
            s_pts = cam.pos[None, :] + _STAR_DIRS * F32(220.0)
            psx, psy, psd, pok = cam.project(s_pts)
            if pok.any():
                si = np.flatnonzero(pok)
                tw = (F32(0.55) + F32(0.45) * np.sin(F32(self.t * 3.0) + _STAR_PH[si])) * F32(0.88 + 0.22 * kick)
                stamper.soft_splat(
                    fb, psx[si], psy[si], psd[si], _STAR_SZ[si],
                    _STAR_COLS[si] * tw[:, None],
                    additive=True, mat_id=MAT_STAR, depth_test=True,
                )
        else:
            # Soaring coastal seagulls silhouetted against the sunlit tropical / sunset sky!
            g_pa, g_pb = [], []
            for gi in range(3):
                gp = (self.t * (0.075 + 0.018 * gi) + gi * 0.33) % 1.0
                gx_o = -52.0 + 104.0 * gp
                gy_o = 22.0 + 5.5 * math.sin(self.t * 0.8 + gi * 2.1)
                flap = 0.85 * math.sin(self.t * 6.4 + gi * 2.0)
                cen = cam.pos + cam.fwd * F32(115.0) + cam.right * F32(gx_o) + cam.up * F32(gy_o)
                wl = cen - cam.right * F32(2.6) + cam.up * F32(0.65 + flap)
                wr = cen + cam.right * F32(2.6) + cam.up * F32(0.65 + flap)
                g_pa.extend((wl, cen))
                g_pb.extend((cen, wr))
            gcol = hex_rgb("#ffffff") if look["label"] == "DOLPHIN PARK" else _C_GULL
            draw_line_3d(fb, cam, np.asarray(g_pa, F32), np.asarray(g_pb, F32), gcol, width_px=0.85, mat_id=MAT_SKY, alpha=0.85)

    # -- batched 3D landmarks, slalom buoys, chevron ramps, arches & dolphins --
    def _render_world_props(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        course: StreamingWaterCourse,
        wf: WaveField,
        look: dict,
        telem,
    ) -> None:
        s_o = self._s_anchor
        x_o = self._x_anchor
        vname = course.variant
        W = fb.W
        kick = float(getattr(telem, "kick_env", 0.20)) if telem else 0.20
        energy = float(getattr(telem, "energy", 0.50)) if telem else 0.50
        is_night = look["night"]

        vb_l, tb_l, cb_l, mb_l, eb_l = [], [], [], [], []
        voff = 0

        def push(v: np.ndarray, t: np.ndarray, c: np.ndarray, m: np.ndarray, e: np.ndarray):
            nonlocal voff
            vb_l.append(v)
            tb_l.append(t + voff)
            cb_l.append(c)
            mb_l.append(m)
            eb_l.append(e)
            voff += len(v)

        def visible_sphere(px: float, py: float, pz: float, rad: float) -> bool:
            xc, _, zc = cam._pt_to_cam(px, py, pz)
            if zc < -rad or zc > 170.0 + rad:
                return False
            if zc <= cam._fnear:
                return True
            sx = cam._fcx + cam._ff * xc / zc
            pr = rad * cam._ff / zc
            return (sx + pr >= -12.0) and (sx - pr <= W + 12.0)

        beacon_pts: list[list[float]] = []
        beacon_r: list[float] = []
        beacon_cols: list[np.ndarray] = []
        vol_beams: list[tuple[np.ndarray, np.ndarray, float, float, np.ndarray, float]] = []
        claude_arch_pos: np.ndarray | None = None
        claude_arch_d: float = 999.0

        # 1. Flanking Variant Landmarks (Palm Islands / Lighthouse & Piers / Twilight City Skyline)
        for lm in course.landmarks:
            ds = lm.s - s_o
            if ds < -32.0 or ds > 165.0:
                continue
            xl = lm.x - x_o
            zl = -ds
            rad_c = 22.0 * lm.scale
            if not visible_sphere(xl, 6.0, zl, rad_c):
                continue

            if lm.kind == "island":
                tv, tt, tc, tm, te = PALM_ISLAND_TEMPLATES[lm.style % len(PALM_ISLAND_TEMPLATES)]
                cy, sy = math.cos(lm.yaw), math.sin(lm.yaw)
                R = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], F32)
                wv = (tv * F32(lm.scale)) @ R.T + v3(xl, 0.0, zl)
                push(wv, tt, tc, tm, te)
            elif lm.kind == "lighthouse":
                tv, tt, tc, tm, te = LIGHTHOUSE_TEMPLATE
                wv = tv * F32(lm.scale) + v3(xl, 0.0, zl)
                push(wv, tt, tc, tm, te)
                # Rotating golden lighthouse lantern beam!
                top_p = v3(xl, 16.7 * lm.scale, zl)
                ang_b = self.t * 1.15 + lm.uid * 0.9
                beam_dir = normalize3(v3(math.cos(ang_b), -0.14, math.sin(ang_b)))
                vol_beams.append((top_p, top_p + beam_dir * F32(42.0), 0.7, 5.2, _C_LIGHT_BEAM, 0.24))
                beacon_pts.append([float(top_p[0]), float(top_p[1]), float(top_p[2])])
                beacon_r.append(2.4)
                beacon_cols.append(_C_LIGHT_BEAM * F32(0.85))
            elif lm.kind == "pier":
                tv, tt, tc, tm, te = PIER_TEMPLATE
                wv = tv + v3(xl, 0.0, zl)
                push(wv, tt, tc, tm, te)
            else:
                tv, tt, tc, tm, te = SKYLINE_TEMPLATES[lm.style % len(SKYLINE_TEMPLATES)]
                wv = tv * F32(lm.scale) + v3(xl, 0.0, zl)
                push(wv, tt, tc, tm, te)
                # Sweeping harbor searchlight cones from Twilight City waterfront!
                if (lm.uid & 1) == 0 and ds > 6.0 and ds < 135.0:
                    orig = v3(xl - lm.side * 6.5, 2.4, zl)
                    sw = math.sin(self.t * (0.75 + 0.12 * (lm.uid % 3)) + lm.uid)
                    targ = v3(xl - lm.side * (18.0 + 16.0 * sw), 48.0, zl - 10.0 * math.cos(self.t * 0.55 + lm.uid))
                    bcol = _C_NEON_CYN if (lm.uid % 4 == 0) else _C_NEON_PNK
                    vol_beams.append((orig, targ, 0.72, 6.4, bcol, 0.25 + 0.12 * energy))

        # 2. Checkered Start/Finish Floating Pontoon Arch Gates
        av, at, ac, am, ae = ARCH_TEMPLATES[vname]
        for gs, gcx in course.gates:
            ds = gs - s_o
            if ds < -10.0 or ds > 150.0:
                continue
            xl = gcx - x_o
            zl = -ds
            if not visible_sphere(xl, 3.8, zl, 14.5):
                continue
            wh, _, _ = wf.sample_scalar(xl, zl)
            wv = av + v3(xl, wh * 0.45, zl)
            push(wv, at, ac, am, ae)
            # Track closest visible arch so Claude starburst cheers atop the banner!
            if 2.0 < ds < claude_arch_d:
                claude_arch_d = ds
                claude_arch_pos = v3(xl, wh * 0.45 + 8.65, zl)

        # 3. Floating Wave Race 64 Chevron Jump Ramps!
        rv, rt, rc, rm, re = RAMP_TEMPLATE
        em_r_mul = F32(1.45 if is_night else 0.95 + 0.35 * kick)
        for ramp in course.ramps:
            ds = (ramp.s_lip - 0.5 * ramp.length) - s_o
            if ds < -12.0 or ds > 135.0:
                continue
            xl = ramp.x - x_o
            zl = -ds
            if not visible_sphere(xl, 1.1, zl, 5.5):
                continue
            wh, dhx, dhz = wf.sample_scalar(xl, zl)
            R_rmp = _rot_ypr(0.0, -dhz * 0.30, dhx * 0.30)
            wv = (rv @ R_rmp.T) + v3(xl, wh * 0.55, zl)
            push(wv, rt, rc, rm, re * em_r_mul)
            # Glowing lip launch markers
            lip_z = -(ramp.s_lip - s_o)
            for sx in (-ramp.half_w, ramp.half_w):
                beacon_pts.append([xl + sx, wh * 0.55 + ramp.lip_h + 0.25, lip_z])
                beacon_r.append(0.55)
                beacon_cols.append(_C_NEON_CYN * F32(0.85 if is_night else 0.45))

        # 4. Bobbing Red (pass RIGHT) & Yellow (pass LEFT) Slalom Buoys!
        for b in course.buoys:
            ds = b.s - s_o
            if ds < -10.0 or ds > 130.0:
                continue
            xl = b.x - x_o
            zl = -ds
            if not visible_sphere(xl, 1.0, zl, 2.2):
                continue
            wh, dhx, dhz = wf.sample_scalar(xl, zl)
            # Buoys rock naturally with the exact local wave surface normal!
            pitch_b = max(-0.42, min(0.42, -dhz * 0.85 + 0.08 * math.sin(self.t * 3.4 + b.uid)))
            roll_b = max(-0.42, min(0.42, dhx * 0.85 + 0.08 * math.cos(self.t * 2.9 + b.uid)))
            R_b = _rot_ypr(0.0, pitch_b, roll_b)
            bv, bt, bc, bm, be = BUOY_TEMPLATES[b.is_red]
            wv = (bv @ R_b.T) + v3(xl, wh + 0.02, zl)
            em_mul = F32((1.55 if is_night else 0.75) + 1.35 * b.flash + 0.35 * kick)
            push(wv, bt, bc, bm, be * em_mul)
            # Crisp navigation beacon atop buoy (subtle crisp glint in daylight, glowing halo at sunset/night!)
            if is_night or vname == "sunset_bay" or b.flash > 0.12:
                top_b = v3(xl, wh + 0.02, zl) + R_b @ v3(0.0, 2.04, 0.0)
                beacon_pts.append([float(top_b[0]), float(top_b[1]), float(top_b[2])])
                beacon_r.append((0.36 if is_night else 0.22) + 0.30 * b.flash)
                b_glow = (hex_rgb("#ff4058") if b.is_red else hex_rgb("#ffe444")) * F32((0.88 if is_night else 0.42) + 0.75 * b.flash)
                beacon_cols.append(b_glow)

        # 5. Dolphin Park Leaping 3D Dolphins!
        if vname == "dolphin_park":
            dv, dt_i, dc, dm, de = DOLPHIN_TEMPLATE
            for pod in course.dolphins:
                ds = pod.s - s_o
                if ds < -10.0 or ds > 115.0:
                    continue
                xl = pod.x - x_o
                zl = -ds
                if not visible_sphere(xl, 2.2, zl, 8.5):
                    continue
                # Staggered pair so at least one sculpted dolphin is leaping gracefully almost constantly!
                for k_d in range(2):
                    cyc = ((self.t + pod.phase + k_d * (pod.period * 0.46)) / pod.period) % 1.0
                    if cyc >= 0.68:
                        continue
                    u = cyc / 0.68
                    dx_d = xl + k_d * pod.side * 1.8 - pod.side * (u - 0.5) * 2.6
                    dz_d = zl + (0.5 - u) * 8.6
                    wh_d, _, _ = wf.sample_scalar(dx_d, dz_d)
                    arc_y = wh_d - 0.50 + 3.85 * math.sin(u * math.pi)
                    dy_du = 3.85 * math.pi * math.cos(u * math.pi)
                    d_pitch = -math.atan2(dy_du, 8.6)
                    d_yaw = math.pi - pod.side * 0.28
                    R_d = _rot_ypr(d_yaw, d_pitch, 0.14 * pod.side * math.sin(u * math.pi))
                    wv = ((dv * F32(1.38)) @ R_d.T) + v3(dx_d, arc_y, dz_d)
                    push(wv, dt_i, dc, dm, de)

                    if u < 0.14 or u > 0.86:
                        beacon_pts.append([dx_d, wh_d + 0.18, dz_d])
                        beacon_r.append(0.85)
                        beacon_cols.append(look["foam_col"] * F32(0.72))

        if vb_l:
            rasterize_triangles(
                fb,
                cam,
                np.concatenate(vb_l, axis=0),
                np.concatenate(tb_l, axis=0),
                np.concatenate(cb_l, axis=0),
                mat_ids=np.concatenate(mb_l, axis=0),
                emissive=np.concatenate(eb_l, axis=0),
                light_dir=look["light_dir"],
                light_col=look["light_col"],
                amb_sky=look["amb_sky"],
                amb_gnd=look["amb_gnd"],
                fog_col=look["fog"],
                fog_dist=152.0,
                cull_back=True,
                spec_strength=0.22,
                spec_power=24.0,
            )

        # Volumetric lighthouse & Twilight City searchlight cones
        for orig, targ, r0, r1, bcol, inten in vol_beams:
            draw_volumetric_beam_3d(fb, cam, orig, targ, r0, r1, bcol, intensity=inten, mat_id=MAT_GLOW)

        # Cheerful Claude starburst race-marshal hovering above the checkered Start/Finish arch!
        if claude_arch_pos is not None:
            if claude_arch_d < 52.0:
                draw_claude_3d(
                    fb, cam, claude_arch_pos, yaw=0.0, scale=1.35, pulse=kick, energy=energy,
                    light_dir=look["light_dir"], t=self.t, expr="happy", lod=0,
                )
            else:
                beacon_pts.append([float(claude_arch_pos[0]), float(claude_arch_pos[1]), float(claude_arch_pos[2])])
                beacon_r.append(1.4)
                beacon_cols.append(CLAUDE["color"] * F32(0.95))

        if beacon_pts:
            bp = np.asarray(beacon_pts, F32)
            br = np.asarray(beacon_r, F32)
            bc = np.asarray(beacon_cols, F32)
            psx, psy, psd, pok = cam.project(bp)
            if pok.any():
                vi = np.flatnonzero(pok)
                fb.get_stamper().soft_splat(
                    fb, psx[vi], psy[vi], psd[vi],
                    np.minimum(cam.pixel_radius(br[vi], psd[vi]), F32(8.0)),
                    bc[vi], additive=True, mat_id=MAT_GLOW, depth_test=True,
                )

    # -- 4 sculpted 3D jetskis, 4 signature girls & sparkling water spray --
    def _render_racers_and_spray(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, telem) -> None:
        s_o = self._s_anchor
        x_o = self._x_anchor
        W = fb.W
        ld = look["light_dir"]
        is_night = look["night"]
        energy = float(getattr(telem, "energy", 0.50)) if telem else 0.50
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        beat_ph = float(getattr(telem, "beat_phase", 0.0)) if telem else 0.0

        r_lights = ()
        if is_night:
            r_lights = (
                (v3(0.0, 5.2, -2.0), hex_rgb("#c4e0ff") * F32(0.92), 16.0),
                (v3(-3.0, 1.5, 0.0), _C_NEON_CYN * F32(0.62), 9.0),
                (v3(3.0, 1.5, 0.0), _C_NEON_PNK * F32(0.62), 9.0),
            )

        # 1. Batch ALL visible sculpted 3D jetski hulls into ONE rasterize_triangles call!
        hv_l, ht_l, hc_l, hm_l, he_l = [], [], [], [], []
        voff = 0
        vis_racers = []
        em_hull = F32(1.45 if is_night else 0.72)

        for r in self._racers:
            pos = v3(r.x - x_o, r.y, -(r.s - s_o))
            xc, _, zc = cam._pt_to_cam(float(pos[0]), float(pos[1]) + 0.8, float(pos[2]))
            if zc <= cam._fnear or zc > 115.0:
                continue
            sx = cam._fcx + cam._ff * xc / zc
            pr = 2.6 * cam._ff / zc
            if sx + pr < -10.0 or sx - pr > W + 10.0:
                continue
            R_h = _rot_ypr(r.yaw, r.pitch, r.roll)
            tv, tt, tc, tm, te = JETSKI_TEMPLATES[r.key]
            hv_l.append((tv @ R_h.T) + pos)
            ht_l.append(tt + voff)
            hc_l.append(tc)
            hm_l.append(tm)
            he_l.append(te * em_hull)
            voff += len(tv)
            vis_racers.append((zc, r, pos, R_h))

        if hv_l:
            rasterize_triangles(
                fb,
                cam,
                np.concatenate(hv_l, axis=0),
                np.concatenate(ht_l, axis=0),
                np.concatenate(hc_l, axis=0),
                mat_ids=np.concatenate(hm_l, axis=0),
                emissive=np.concatenate(he_l, axis=0),
                light_dir=ld,
                light_col=look["light_col"],
                amb_sky=look["amb_sky"] * F32(1.15),
                amb_gnd=look["amb_gnd"] * F32(1.15),
                point_lights=r_lights,
                fog_col=look["fog"],
                fog_dist=145.0,
                cull_back=True,
                spec_strength=0.45,
                spec_power=32.0,
            )

        # 2. Draw all 4 girls riding dynamically on their jetskis (smart distance LOD!)
        vis_racers.sort(key=lambda pair: pair[0], reverse=True)
        proxy_pts, proxy_r, proxy_cols = [], [], []
        splat_pts, splat_r, splat_cols = [], [], []
        pump = -0.04 * (0.5 + 0.5 * math.cos(beat_ph * math.tau))
        # Zero-cost camera-biased portrait key light so faces, goggles & expressions pop cleanly in front-3/4 views!
        char_ld = normalize3(
            v3(
                float(ld[0]) * 0.42 - float(cam.fwd[0]) * 0.72,
                max(0.38, float(ld[1]) * 0.46 - float(cam.fwd[1]) * 0.35 + 0.34),
                float(ld[2]) * 0.42 - float(cam.fwd[2]) * 0.72,
            )
        )

        for zc, r, pos, R_h in vis_racers:
            # Subtle under-hull neon glow in Twilight City
            if is_night:
                splat_pts.append(pos + R_h @ v3(0.0, 0.12, -1.15))
                splat_r.append(0.85)
                splat_cols.append(r.wake_tint * F32(0.42 + 0.20 * energy))

            is_standing = r.standing > 0.52
            # Align rider right onto saddle (`y=0.18, z=-0.16`) or standing in footwells (`y=0.22, z=-0.22`)!
            mount_off = v3(0.0, 0.22 if is_standing else 0.18, -0.22 if is_standing else -0.16)
            rider_pos = pos + R_h @ mount_off

            if zc > 28.0:
                # Ultra-fast 3D multi-sphere silhouette proxy for far background racers (<10px tall)
                kup = R_h[:, 1]
                kfwd = R_h[:, 2]
                kright = R_h[:, 0]
                h_p = rider_pos + kup * F32(1.30)
                t_p = rider_pos + kup * F32(0.88)
                if r.key == "gemma":
                    proxy_pts.extend((t_p, h_p - kfwd * F32(0.18), h_p, h_p + kup * F32(0.18)))
                    proxy_r.extend((0.26, 0.30, 0.28, 0.32))
                    proxy_cols.extend((GEMMA["white"], GEMMA["hair"], GEMMA["skin"], GEMMA["beret"]))
                elif r.key == "neon":
                    proxy_pts.extend((t_p, h_p - kfwd * F32(0.18), h_p + kright * F32(0.28), h_p - kright * F32(0.28), h_p))
                    proxy_r.extend((0.25, 0.28, 0.16, 0.16, 0.28))
                    proxy_cols.extend((NEON["jacket_hi"], NEON["hair"], NEON["cyan"], NEON["pink"], NEON["skin"]))
                elif r.key == "kimi":
                    proxy_pts.extend((t_p, h_p - kfwd * F32(0.20), h_p))
                    proxy_r.extend((0.25, 0.32, 0.28))
                    proxy_cols.extend((KIMI["black"], KIMI["hair"], KIMI["skin"]))
                else:
                    proxy_pts.extend((t_p, h_p, h_p + kup * F32(0.24) + kright * F32(0.24), h_p + kup * F32(0.24) - kright * F32(0.24)))
                    proxy_r.extend((0.25, 0.28, 0.15, 0.15))
                    proxy_cols.extend((DIPSY["blue"], DIPSY["skin"], DIPSY["hair"], DIPSY["hair"]))
                continue

            # Expressive Wave Race 64 arm pose & face expression!
            if r.airborne:
                expr = "hype" if r.trick_kind in ("backflip", "barrel_roll") else ("wink" if r.key == "gemma" else "happy")
                if r.trick_kind == "superman":
                    arm_l, arm_r = "cheer", "wave"
                elif r.trick_kind == "spin360":
                    arm_l, arm_r = "balance", "wave"
                else:
                    arm_l, arm_r = "steer", "cheer"
            else:
                if r.turbo_t > 0.3 or is_drop:
                    expr = "happy" if r.key in ("gemma", "kimi") else "smug"
                    arm_l = "steer"
                    arm_r = "wave" if (r.key == "gemma" and r.turbo_t > 0.8 and abs(r.roll) < 0.22) else "steer"
                else:
                    expr = "smug" if r.key == "gemma" else ("focused" if r.key == "neon" else "smile")
                    arm_l, arm_r = "steer", "steer"

            # Rider leans athletically forward (+pitch) over handlebars and banks with craft!
            body_pitch = r.pitch + (0.20 if not r.airborne else 0.14)
            body_roll = r.roll * 1.05
            # Match snowboard.py's proven LOD threshold: lod=0 at <=160x48 keeps 100% anime face & silhouette at ~1.6x speed!
            char_lod = 1 if (zc < 9.0 and fb.H >= 136) else 0
            sc_r = 1.08

            if r.key == "gemma":
                draw_gemma_3d(
                    fb, cam, rider_pos, yaw=r.yaw, pitch=body_pitch, roll=body_roll,
                    scale=sc_r, outfit="racer", expr=expr, arm_l=arm_l, arm_r=arm_r,
                    head_bob=pump, hair_sway=r.hair_sway, light_dir=char_ld,
                    point_lights=r_lights, goggles=True, t=self.t, seated=(not is_standing), lod=char_lod,
                )
            elif r.key == "neon":
                draw_neon_3d(
                    fb, cam, rider_pos, yaw=r.yaw, pitch=body_pitch, roll=body_roll,
                    scale=sc_r, outfit="racer", expr=expr, arm_l=arm_l, arm_r=arm_r,
                    head_bob=pump, hair_sway=r.hair_sway, light_dir=char_ld,
                    point_lights=r_lights, goggles=True, t=self.t, seated=(not is_standing), lod=char_lod,
                )
            elif r.key == "kimi":
                draw_kimi_3d(
                    fb, cam, rider_pos, yaw=r.yaw, pitch=body_pitch, roll=body_roll,
                    scale=sc_r, outfit="racer", expr=expr, arm_l=arm_l, arm_r=arm_r,
                    head_bob=pump, hair_sway=r.hair_sway, light_dir=char_ld,
                    point_lights=r_lights, t=self.t, seated=(not is_standing), lod=char_lod,
                )
            else:
                draw_dipsy_3d(
                    fb, cam, rider_pos, yaw=r.yaw, pitch=body_pitch, roll=body_roll,
                    scale=sc_r, outfit="racer", expr=expr, arm_l=arm_l, arm_r=arm_r,
                    head_bob=pump, hair_sway=r.hair_sway, light_dir=char_ld,
                    point_lights=r_lights, t=self.t, seated=(not is_standing), lod=char_lod,
                )

        stamper = fb.get_stamper()
        if proxy_pts:
            pp = np.asarray(proxy_pts, F32)
            pr = np.asarray(proxy_r, F32)
            pc = np.asarray(proxy_cols, F32)
            psx, psy, psd, pok = cam.project(pp)
            if pok.any():
                vi = np.flatnonzero(pok)
                stamper.stamp_discs(
                    fb, psx[vi], psy[vi], psd[vi],
                    np.minimum(cam.pixel_radius(pr[vi], psd[vi]), F32(6.5)),
                    pc[vi], mat_id=MAT_CHAR, alpha=1.0, dome=0.22,
                )

        if splat_pts:
            sp = np.asarray(splat_pts, F32)
            sr = np.asarray(splat_r, F32)
            sc = np.asarray(splat_cols, F32)
            psx, psy, psd, pok = cam.project(sp)
            if pok.any():
                vi = np.flatnonzero(pok)
                stamper.soft_splat(
                    fb, psx[vi], psy[vi], psd[vi],
                    np.minimum(cam.pixel_radius(sr[vi], psd[vi]), F32(9.0)),
                    sc[vi], additive=True, mat_id=MAT_GLOW, depth_test=True,
                )

        # 3. Sparkling Rooster-Tail Jet Spray, Carve Fans & Splashdown Plumes!
        alive = self._sp_age < self._sp_life
        if alive.any():
            ai = np.flatnonzero(alive)
            frac = self._sp_age[ai] / np.maximum(self._sp_life[ai], F32(1e-4))
            pts = self._sp_pos[ai]
            psx, psy, psd, pok = cam.project(pts)
            if pok.any():
                vi = np.flatnonzero(pok)
                idx = ai[vi]
                fv = frac[vi]
                rad_w = self._sp_rad[idx] * (F32(0.65) + F32(0.72) * fv)
                rad_px = np.minimum(cam.pixel_radius(rad_w, psd[vi]), F32(2.8))
                alpha = np.clip((F32(1.0) - fv) * F32(0.86), F32(0.12), F32(0.88))

                sp_base = look["spray_col"] * F32(1.12 if not is_night else 1.28)
                cols = np.broadcast_to(sp_base, (len(idx), 3)).copy()
                tints = self._sp_tint[idx]
                for t_code, t_col in ((1, _C_NEON_CYN), (2, _C_NEON_PNK), (3, _C_NEON_GLD)):
                    tm_c = tints == U8(t_code)
                    if tm_c.any():
                        cols[tm_c] = cols[tm_c] * F32(0.45) + t_col * F32(0.65)

                stamper.stamp_discs(
                    fb, psx[vi], psy[vi], psd[vi], rad_px, cols,
                    mat_id=MAT_SNOW, alpha=alpha, dome=0.06,
                )
                # Crisp backlit water-droplet sparkle right behind jet nozzles!
                spark = fv < F32(0.40)
                if spark.any():
                    si = np.flatnonzero(spark)
                    gl_k = F32(0.45 if is_night else 0.30)
                    stamper.soft_splat(
                        fb, psx[vi[si]], psy[vi[si]], psd[vi[si]],
                        np.minimum(rad_px[si] * F32(0.85), F32(2.0)),
                        cols[si] * gl_k, additive=True, mat_id=MAT_GLOW, depth_test=True,
                    )

    # -- main render pipeline ----------------------------------------------
    def _render_frame_3d(self, W: int, H: int, telem) -> FrameBuffer3D:
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        fb = self._fb
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        vname = self.variants[self.variant % len(self.variants)]
        look = _LOOKS[vname]
        course = self._get_course()
        course.advance_to(self._s_anchor + 225.0)
        wf = WaveField(self.t, self._chop, s_offset=self._s_anchor, x_offset=self._x_anchor)

        cam = self._setup_camera(W, H, wf, telem)

        # 1. Water-First 3D Stokes Wave Heightfield + Kelvin V-Wakes + Hull Shadows -> writes exact fb.zbuf!
        self._render_water(fb, cam, wf, look, telem)
        # 2. Masked Sky, Sun/Moon, Clouds/Stars, Horizon Ridge & Seagulls (skips ~55% occluded sky pixels!)
        sky_mask = fb.zbuf >= F32(1e5)
        self._render_sky(fb, cam, look, telem, sky_mask)
        # 3. Batched Landmarks, Slalom Buoys, Floating Chevron Ramps, Pontoon Gate, Leaping Dolphins & Claude!
        self._render_world_props(fb, cam, course, wf, look, telem)
        # 4. 4 Sculpted 3D Jetskis, Gemma/Neon/Kimi/Dipsy & Rooster-Tail Water Spray!
        self._render_racers_and_spray(fb, cam, look, telem)

        # 5. Crisp Post-FX: bloom + filmic tonemapping + subtle vignette
        rgb = add_bloom(fb.rgb, threshold=look["bloom_th"], strength=look["bloom_str"], radius=2)
        rgb = tonemap_soft(rgb, exposure=look["exposure"])
        rgb = apply_vignette(rgb, strength=look["vignette"])
        fb.rgb[:] = rgb
        return fb

    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W = px.shape[0], px.shape[1]
        if H < 2 or W < 1:
            return px
        fb = self._render_frame_3d(W, H, telem)
        px[:] = np.clip(fb.rgb, F32(0.0), F32(1.0))
        return px

    def render(self, cv, mode: str = "ascii", telem=None) -> None:
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        W, H = max(1, cv.w), max(2, cv.h * 2)
        fb = self._render_frame_3d(W, H, telem)
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.34,
            gamma=self.gamma,
            floor=self.floor,
            bgfill=self.bgfill,
        )
        self.draw_overlay(cv, telem)

    # -- nostalgic Wave Race 64 minimal corner HUD -------------------------
    def draw_overlay(self, cv, telem=None) -> None:
        w, h = cv.w, cv.h
        if w < 64 or h < 16:
            return
        vname = self.variants[self.variant % len(self.variants)]
        look = _LOOKS[vname]
        hero = self._racers[0]

        place_info = {
            1: ("1ST", (1.00, 0.88, 0.28)),
            2: ("2ND", (0.58, 0.94, 1.00)),
            3: ("3RD", (1.00, 0.64, 0.34)),
            4: ("4TH", (1.00, 0.44, 0.52)),
        }
        p_txt, p_col = place_info.get(self._place, ("1ST", (1.0, 0.88, 0.28)))

        # Top-left: Position, Lap, Wave Race MAX POWER gauge & Speed!
        lx, ly = 2, 2
        cv.shade(lx, ly, 23, 2, 0.30)
        cv.fill(lx, ly, 23, 2, " ")
        cv.text(lx + 1, ly, f"#{p_txt}", p_col)
        cv.text(lx + 6, ly, f"LAP {self._lap}/3", look["hud_fg"])
        kmh = int(round(hero.speed * 3.15))
        cv.text(lx + 14, ly, f"{kmh:2d} KM/H", look["hud_acc"])

        pips = "█" * self._power_pips + "░" * (5 - self._power_pips)
        pwr_col = look["hud_gold"] if self._power_pips >= 5 else look["hud_acc"]
        pwr_lbl = "MAX POWER!" if self._power_pips >= 5 else f"PWR {pips}"
        cv.text(lx + 1, ly + 1, pwr_lbl, pwr_col)
        if hero.turbo_t > 0.0:
            cv.text(lx + 13, ly + 1, ">> TURBO!", (1.0, 0.90, 0.32))
        else:
            cv.text(lx + 13, ly + 1, "R>  <Y", (0.98, 0.42, 0.46))

        # Top-right: Course name + live Wave Race 64 trick callout banner!
        tag = f" {look['label']} "
        rx = w - len(tag) - 2
        if rx > lx + 25:
            cv.shade(rx, ly, len(tag), 1, 0.28)
            cv.text(rx, ly, tag, look["hud_fg"])

        any_air = any(r.airborne for r in self._racers[:2])
        if (any_air or self._trick_banner_t > 0.0) and self._trick_banner:
            if not any_air and self._trick_land_flash > 0.0:
                t_txt = f" * {self._trick_banner} SPLASH! "
                fg = look["hud_gold"]
            else:
                t_txt = f" * {self._trick_banner} "
                fg = look["hud_gold"] if any_air else look["hud_acc"]
            tx = w - len(t_txt) - 2
            if tx > lx + 25 and ly + 1 < h - 3:
                cv.shade(tx, ly + 1, len(t_txt), 1, 0.26)
                cv.text(tx, ly + 1, t_txt, fg)
