# SPDX-License-Identifier: AGPL-3.0-or-later
"""Supersonic Fighter Jets — 3D stealth fighters, Mach diamonds & cockpit HUD.

Renders true 3D-projected swept-wing twin-tail stealth fighter jets executing
phrase-synced banking maneuvers with roaring Mach-diamond afterburner plumes,
snare-triggered Prandtl-Glauert vapor cones, streaming wingtip contrails, and
fast-scrolling 3D canyon mesas, luminous Liquid D&B cloud seas with god-rays,
or a nocturnal dogfight with decoy flares & tracer bursts — framed by an
authentic glowing ASCII fighter-cockpit HUD overlay.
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


# ---------------------------------------------------------------------------
# True 3D Swept-Wing Twin-Tail Stealth Fighter Mesh (local +Z nose, +X right, +Y up)
# ---------------------------------------------------------------------------

def _build_fighter_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Return (triangles (N,3,3) float32, material_ids (N,) int32).

    Materials:
      0 = dorsal stealth fuselage / titanium upper hull
      1 = swept delta wings & tailplanes
      2 = dark ventral belly / intakes / rear exhaust bulkhead
      3 = golden-cyan tinted bubble canopy
      4 = canted twin vertical tail stabilizers (squadron accent)
    """
    tris: list[list[tuple[float, float, float]]] = []
    mats: list[int] = []

    def tri(a, b, c, mat: int):
        tris.append([a, b, c])
        mats.append(mat)

    def quad(a, b, c, d, mat: int):
        tri(a, b, c, mat)
        tri(a, c, d, mat)

    # Key hull stations
    nose = (0.0, 0.02, 1.72)
    spine_f = (0.0, 0.17, 0.58)
    chine_fl = (-0.28, 0.01, 0.55)
    chine_fr = (0.28, 0.01, 0.55)
    keel_f = (0.0, -0.14, 0.45)

    dorsal_ml = (-0.25, 0.18, -0.52)
    dorsal_mr = (0.25, 0.18, -0.52)
    chine_ml = (-0.42, 0.01, -0.55)
    chine_mr = (0.42, 0.01, -0.55)
    keel_m = (0.0, -0.16, -0.55)

    tail_ul = (-0.29, 0.12, -1.04)
    tail_ur = (0.29, 0.12, -1.04)
    tail_bl = (-0.29, -0.09, -1.04)
    tail_br = (0.29, -0.09, -1.04)

    # Forward nose cone & faceted stealth upper hull
    tri(nose, chine_fl, spine_f, 0)
    tri(nose, spine_f, chine_fr, 0)
    tri(nose, keel_f, chine_fl, 2)
    tri(nose, chine_fr, keel_f, 2)

    # Mid fuselage dorsal deck & faceted flanks
    tri(spine_f, dorsal_ml, dorsal_mr, 0)
    tri(spine_f, chine_fl, dorsal_ml, 0)
    tri(spine_f, dorsal_mr, chine_fr, 0)
    quad(chine_fl, chine_ml, dorsal_ml, spine_f, 0)
    quad(spine_f, dorsal_mr, chine_mr, chine_fr, 0)

    # Rear engine nacelles deck & rear exhaust plate
    quad(dorsal_ml, tail_ul, tail_ur, dorsal_mr, 0)
    quad(chine_ml, tail_bl, tail_ul, dorsal_ml, 2)
    quad(dorsal_mr, tail_ur, tail_br, chine_mr, 2)
    quad(tail_ul, tail_bl, tail_br, tail_ur, 2)

    # Ventral belly
    quad(chine_fl, keel_f, keel_m, chine_ml, 2)
    quad(keel_f, chine_fr, chine_mr, keel_m, 2)
    tri(keel_m, tail_bl, chine_ml, 2)
    tri(keel_m, chine_mr, tail_br, 2)
    tri(keel_m, tail_br, tail_bl, 2)

    # Sleek bubble canopy
    can_f = (0.0, 0.12, 1.08)
    can_top = (0.0, 0.31, 0.56)
    can_l = (-0.15, 0.15, 0.52)
    can_r = (0.15, 0.15, 0.52)
    can_b = (0.0, 0.18, 0.02)
    tri(can_f, can_l, can_top, 3)
    tri(can_f, can_top, can_r, 3)
    tri(can_top, can_l, can_b, 3)
    tri(can_top, can_b, can_r, 3)

    # Wide swept stealth delta main wings (left & right)
    for s in (-1.0, 1.0):
        w_rf = (s * 0.30, 0.02, 0.48)
        w_tf = (s * 1.72, -0.02, -0.42)
        w_tr = (s * 1.64, -0.02, -0.74)
        w_rr = (s * 0.40, 0.01, -0.64)
        if s > 0:
            quad(w_rf, w_rr, w_tr, w_tf, 1)
        else:
            quad(w_rf, w_tf, w_tr, w_rr, 1)

        # Horizontal tailplanes (elevators)
        e_rf = (s * 0.32, 0.01, -0.72)
        e_tf = (s * 0.96, -0.02, -1.16)
        e_tr = (s * 0.86, -0.02, -1.34)
        e_rr = (s * 0.28, 0.01, -1.08)
        if s > 0:
            quad(e_rf, e_rr, e_tr, e_tf, 1)
        else:
            quad(e_rf, e_tf, e_tr, e_rr, 1)

        # Slim canted twin vertical tail stabilizers (sleek metallic F-22/Su-57 V-fins)
        v_bf = (s * 0.24, 0.13, -0.52)
        v_br = (s * 0.28, 0.11, -1.04)
        v_tf = (s * 0.44, 0.48, -0.88)
        v_tr = (s * 0.46, 0.44, -1.14)
        if s > 0:
            quad(v_bf, v_br, v_tr, v_tf, 4)
        else:
            quad(v_bf, v_tf, v_tr, v_br, 4)

    return np.array(tris, dtype=np.float32), np.array(mats, dtype=np.int32)


_FIGHTER_TRIS, _FIGHTER_MATS = _build_fighter_mesh()
_SPEC_BARS = "▁▂▃▄▅▆▇█"


def _rot_matrix(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """3x3 aircraft orientation matrix R (pitch around X, yaw around Y, roll around Z)."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    return (ry @ rx @ rz).astype(np.float32)


_VARIANTS = {
    "canyon_run": {
        "sky_top": _hex("#091836"),
        "sky_mid": _hex("#2a3d66"),
        "sky_hor": _hex("#d97c36"),
        "sun": _hex("#fff0bd"),
        "sun_halo": _hex("#e87b30"),
        "sun_dir": np.array([0.32, 0.84, -0.44], dtype=np.float32),
        "jet_hull": _hex("#cddbeb"),
        "jet_wing": _hex("#a4b9d1"),
        "jet_belly": _hex("#4e5f78"),
        "jet_canopy": _hex("#ffc84d"),
        "jet_tail": _hex("#8ea3bd"),
        "rim": _hex("#ffd48a"),
        "hud": (0.24, 1.0, 0.54),
        "hud_hi": (1.0, 0.85, 0.34),
    },
    "mach_clouds": {
        "sky_top": _hex("#060d26"),
        "sky_mid": _hex("#1e2357"),
        "sky_hor": _hex("#c45c90"),
        "sun": _hex("#ffe8f2"),
        "sun_halo": _hex("#58c8f5"),
        "sun_dir": np.array([-0.28, 0.85, -0.44], dtype=np.float32),
        "jet_hull": _hex("#d4e4f7"),
        "jet_wing": _hex("#a6c2e6"),
        "jet_belly": _hex("#4c5d82"),
        "jet_canopy": _hex("#78f5ff"),
        "jet_tail": _hex("#8fb4de"),
        "rim": _hex("#aef2ff"),
        "hud": (0.28, 1.0, 0.68),
        "hud_hi": (0.48, 0.92, 1.0),
    },
    "dogfight": {
        "sky_top": _hex("#030612"),
        "sky_mid": _hex("#0b152e"),
        "sky_hor": _hex("#1b2e52"),
        "sun": _hex("#cde0ff"),
        "sun_halo": _hex("#3c64a8"),
        "sun_dir": np.array([0.25, 0.84, -0.48], dtype=np.float32),
        "jet_hull": _hex("#adc2db"),
        "jet_wing": _hex("#87a0bf"),
        "jet_belly": _hex("#3a495e"),
        "jet_canopy": _hex("#ffba42"),
        "jet_tail": _hex("#7494ba"),
        "rim": _hex("#82d0ff"),
        "hud": (0.26, 1.0, 0.50),
        "hud_hi": (1.0, 0.34, 0.28),
    },
}


@dataclass
class _Flare:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    age: float
    life: float


@dataclass
class _Tracer:
    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float
    age: float


class JetsScene(Scene):
    key = "jets"
    title = "Supersonic Fighter Jets"
    subtitle = "Supersonic formation, Mach diamonds & cockpit HUD"
    default_genre = "liquid"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.14
    gamma = 0.90
    floor = 0.045
    edges = 0.26
    variants = ("canyon_run", "mach_clouds", "dogfight")
    variant_labels = ("Canyon Run", "Mach Clouds", "Dogfight")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._grid_shape: tuple[int, int] = (0, 0)
        self._xn: np.ndarray | None = None
        self._yn: np.ndarray | None = None
        self._aspect: float = 1.6

        # Flight physics & choreography state
        self._dist: float = 0.0
        self._heading: float = 42.0
        self._bank: float = 0.0
        self._pitch: float = 0.0
        self._yaw_rate: float = 0.0
        self._altitude: float = 4200.0
        self._mach: float = 1.65
        self._ab_env: float = 0.35
        self._vapor_env: float = 0.0
        self._reticle_pulse: float = 0.0
        self._barrel_phase: float = 0.0
        self._roll_cd: float = 4.0
        self._was_drop: bool = False
        self._last_snare_hits: int = -1
        self._bandit_screen: tuple[float, float] = (0.0, -0.18)

        # Wingtip contrail histories (list of (sx, sy) normalized coords)
        self._trail_hl: list[tuple[float, float]] = []
        self._trail_hr: list[tuple[float, float]] = []
        self._trail_wl: list[tuple[float, float]] = []
        self._trail_wr: list[tuple[float, float]] = []

        # Dogfight flares & tracers
        self._flares: list[_Flare] = []
        self._tracers: list[_Tracer] = []
        self._rng = np.random.default_rng(2026)

        # Pre-generated starfield for nocturnal dogfight sky
        self._star_x = self._rng.uniform(-1.9, 1.9, 60).astype(np.float32)
        self._star_y = self._rng.uniform(-0.98, 0.05, 60).astype(np.float32)
        self._star_b = self._rng.uniform(0.35, 1.0, 60).astype(np.float32)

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
        # Keep the center hero fighter jet & cockpit reticle unobstructed
        return (int(self.w * 0.28), int(self.h * 0.25), max(14, int(self.w * 0.44)), max(6, int(self.h * 0.46)))

    def update(self, dt: float, telem=None) -> None:
        dt = max(0.0, min(float(dt), 0.1))
        self.t += dt

        phrase = float(getattr(telem, "phrase_phase", (self.t / 22.0) % 1.0)) if telem else (self.t / 22.0) % 1.0
        kick_env = float(getattr(telem, "kick_env", 0.30)) if telem else 0.30
        snare_env = float(getattr(telem, "snare_env", 0.18)) if telem else 0.18
        sub_env = float(getattr(telem, "sub_env", 0.32)) if telem else 0.32
        fx_env = float(getattr(telem, "fx_env", 0.15)) if telem else 0.15
        energy = float(getattr(telem, "energy", 0.50)) if telem else 0.50
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        snare_hits = int(getattr(telem, "snare_hits", 0)) if telem else 0

        # Supersonic forward speed & Mach readout
        target_mach = 1.45 + 0.72 * energy + 0.35 * sub_env + (0.35 if is_drop else 0.0)
        self._mach += (target_mach - self._mach) * min(1.0, dt * 4.5)
        self._dist += dt * (28.0 + 22.0 * self._mach)

        # Phrase-synced graceful banking S-turns & pitch climbs/dives
        target_bank = (
            0.46 * math.sin(phrase * math.tau * 2.0)
            + 0.22 * math.sin(self.t * 1.15)
        )
        # Special crisp high-G aileron roll triggered right when a drop hits (with cooldown)
        self._roll_cd = max(0.0, self._roll_cd - dt)
        drop_edge = is_drop and not self._was_drop
        self._was_drop = is_drop
        if drop_edge and self._barrel_phase <= 0.0 and self._roll_cd <= 0.0:
            self._barrel_phase = 0.001
            self._roll_cd = 10.0
        if self._barrel_phase > 0.0:
            self._barrel_phase += dt * 1.25
            if self._barrel_phase >= 1.0:
                self._barrel_phase = 0.0
            else:
                p = self._barrel_phase
                s_ease = p * p * (3.0 - 2.0 * p)
                target_bank += s_ease * math.tau

        self._bank += (target_bank - self._bank) * min(1.0, dt * 6.5)
        target_pitch = 0.15 * math.sin(phrase * math.tau + 0.6) + 0.08 * math.cos(self.t * 0.85)
        self._pitch += (target_pitch - self._pitch) * min(1.0, dt * 5.0)

        self._yaw_rate = math.sin(self._bank) * 24.0
        self._heading = (self._heading + self._yaw_rate * dt) % 360.0
        base_alt = 1200.0 if self.variant == 0 else (24500.0 if self.variant == 1 else 16800.0)
        self._altitude = base_alt + 650.0 * math.sin(phrase * math.tau + 0.6)

        # Afterburner roar on kick/sub & vapor cone flash on snare!
        ab_target = max(kick_env * 0.95, sub_env * 0.88, energy * 0.55) + (0.28 if is_drop else 0.0)
        self._ab_env = max(self._ab_env * math.exp(-dt * 9.0), min(1.35, ab_target))

        snare_hit_edge = self._last_snare_hits >= 0 and snare_hits != self._last_snare_hits
        self._last_snare_hits = snare_hits
        if snare_hit_edge or snare_env > 0.62:
            self._vapor_env = max(self._vapor_env, 0.95 if snare_hit_edge else snare_env)
            self._reticle_pulse = 1.0
        self._vapor_env *= math.exp(-dt * 7.5)
        self._reticle_pulse = max(0.0, self._reticle_pulse - dt * 4.0)

        # Dogfight flares & tracer bursts
        if self.variants[self.variant % len(self.variants)] == "dogfight":
            bx, by, bz = self._bandit_world_pos()
            if (snare_hit_edge or fx_env > 0.58) and len(self._flares) < 18:
                for side in (-1.0, 1.0):
                    self._flares.append(
                        _Flare(
                            x=bx + side * 0.35,
                            y=by - 0.1,
                            z=bz - 0.5,
                            vx=side * float(self._rng.uniform(1.4, 2.8)),
                            vy=float(self._rng.uniform(-1.8, -0.5)),
                            vz=-float(self._rng.uniform(8.0, 14.0)),
                            age=0.0,
                            life=float(self._rng.uniform(0.9, 1.5)),
                        )
                    )
            if (kick_env > 0.55 or is_drop) and len(self._tracers) < 10 and int(self.t * 14) % 2 == 0:
                hx, hy, hz = self._hero_world_pos()
                side = 1.0 if len(self._tracers) % 2 == 0 else -1.0
                self._tracers.append(
                    _Tracer(
                        x0=hx + side * 0.45,
                        y0=hy - 0.05,
                        z0=hz + 1.0,
                        x1=bx + float(self._rng.uniform(-0.7, 0.7)),
                        y1=by + float(self._rng.uniform(-0.5, 0.5)),
                        z1=bz,
                        age=0.0,
                    )
                )

        # Advance flares & tracers
        alive_f = []
        for f in self._flares:
            f.age += dt
            if f.age < f.life:
                f.x += f.vx * dt
                f.y += f.vy * dt
                f.z += f.vz * dt
                f.vy -= 2.4 * dt
                alive_f.append(f)
        self._flares = alive_f

        alive_t = []
        for tr in self._tracers:
            tr.age += dt
            if tr.age < 0.24:
                alive_t.append(tr)
        self._tracers = alive_t

        # Drift existing wingtip contrail points back toward camera-bottom
        drift_y = dt * 0.65
        drift_x = -math.sin(self._bank) * dt * 0.38
        for trail in (self._trail_hl, self._trail_hr, self._trail_wl, self._trail_wr):
            for i in range(len(trail)):
                tx, ty = trail[i]
                trail[i] = (tx + drift_x, ty + drift_y)
            if len(trail) > 16:
                del trail[:-16]

    def _hero_world_pos(self) -> tuple[float, float, float]:
        # Centered sleekly in lower-mid frame with clean headroom for echelon wingman / bandit
        hx = -0.32 + 0.38 * math.sin(self.t * 0.85) - 0.18 * math.sin(self._bank)
        hy = -0.68 + 0.12 * math.sin(self.t * 1.2)
        hz = 6.7
        return hx, hy, hz

    def _bandit_world_pos(self) -> tuple[float, float, float]:
        # Clearly elevated & ahead of hero's nose in upper dogfight airspace
        bx = 1.15 + 2.1 * math.sin(self.t * 0.82 + 0.7)
        by = 2.95 + 0.45 * math.cos(self.t * 1.15)
        bz = 11.8 + 1.6 * math.sin(self.t * 0.55)
        return bx, by, bz

    def _variant_palette(self) -> dict:
        name = self.variants[self.variant % len(self.variants)]
        return _VARIANTS.get(name, _VARIANTS["canyon_run"])

    def _project_pt(self, x: float, y: float, z: float, focal: float = 1.65) -> tuple[float, float, float]:
        """Project camera-space (x right, y up, z forward) to normalized screen (sx, sy, z)."""
        inv_z = focal / max(z, 0.35)
        return x * inv_z, -y * inv_z, z

    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W = px.shape[0], px.shape[1]
        if H <= 0 or W <= 0:
            return px
        xn, yn, aspect = self._ensure_grid(H, W)
        px_scale = 2.2 / max(float(H), 1.0)
        pal = self._variant_palette()
        vname = self.variants[self.variant % len(self.variants)]

        pad_env = float(getattr(telem, "pad_env", 0.35)) if telem else 0.35
        energy = float(getattr(telem, "energy", 0.50)) if telem else 0.50
        chord_midi = int(getattr(telem, "chord_root_midi", 53)) if telem else 53

        # Horizon gently banks and pitches with the fighter jet's flight attitude!
        cam_roll = -0.14 * math.sin(self._bank)
        cr, sr = math.cos(cam_roll), math.sin(cam_roll)
        # World-tilted horizon coordinates for sky/terrain
        xr = xn * cr - yn * sr
        yr = xn * sr + yn * cr
        horizon_y = -0.10 + self._pitch * 0.45

        # ------------------------------------------------------------------
        # 1. Atmospheric Sky, Sun / God-Rays, and Fast 3D Scrolling Terrain
        # ------------------------------------------------------------------
        sky_t = np.clip((yr + 1.0) / max(horizon_y + 1.0, 0.2), 0.0, 1.0)
        t_lo = np.clip(sky_t * 2.0, 0.0, 1.0)[..., None]
        t_hi = np.clip((sky_t - 0.5) * 2.0, 0.0, 1.0)[..., None]
        sky_hor = pal["sky_hor"].copy()
        if vname == "mach_clouds":
            # Shift twilight aurora/horizon softly with Rhodes chord root & pad_env
            hue_shift = math.sin((chord_midi % 12) * 0.52 + self.t * 0.15)
            sky_hor = np.clip(
                sky_hor + np.array([0.12 * hue_shift, 0.14 * pad_env, 0.18 * (1.0 - hue_shift * 0.5)], dtype=np.float32),
                0.0,
                1.0,
            )

        px[:] = np.where(
            sky_t[..., None] < 0.5,
            pal["sky_top"] * (1.0 - t_lo) + pal["sky_mid"] * t_lo,
            pal["sky_mid"] * (1.0 - t_hi) + sky_hor * t_hi,
        )

        # Backlit Sun / Moon + Volumetric God-Rays
        sun_x = (0.48 if vname == "canyon_run" else (-0.42 if vname == "mach_clouds" else 0.55)) * min(aspect, 1.6) / 1.6
        sun_y = horizon_y - (0.14 if vname != "dogfight" else 0.46)
        d_sun = np.hypot(xr - sun_x, yr - sun_y)
        px += pal["sun_halo"] * (np.exp(-(d_sun / 0.55) ** 2) * (0.45 + 0.25 * pad_env))[..., None]
        sun_r = 0.10 if vname != "dogfight" else 0.065
        sun_a = _aa(d_sun - sun_r, px_scale) * (yr < horizon_y + 0.08)
        px[:] = px * (1.0 - sun_a[..., None]) + pal["sun"] * sun_a[..., None]

        if vname == "mach_clouds":
            # Cinematic diagonal crepuscular god-rays streaming down from the twilight sun break!
            ray_u = (xr - sun_x) * 0.88 - (yr - sun_y) * 0.48
            shafts = (
                0.55 * np.maximum(0.0, np.sin(ray_u * 9.5 + 0.4)) ** 3
                + 0.45 * np.maximum(0.0, np.cos(ray_u * 15.0 - 0.7)) ** 4
            )
            ray_fade = np.exp(-((xr - sun_x - (yr - sun_y) * 0.52) / 0.85) ** 2) * np.clip((yr - (sun_y - 0.05)) * 2.2, 0.0, 1.0)
            px += (pal["sun"] * 0.50 + pal["sun_halo"] * 0.50) * (shafts * ray_fade * (0.24 + 0.24 * pad_env))[..., None]
        elif vname == "dogfight":
            # Crisp nocturnal stars above horizon
            for sx_i, sy_i, sb_i in zip(self._star_x, self._star_y, self._star_b):
                if abs(sx_i) > aspect or sy_i > horizon_y - 0.05:
                    continue
                px_i = int((sx_i / aspect * 0.5 + 0.5) * (W - 1))
                py_i = int((sy_i * 0.5 + 0.5) * (H - 1))
                if 0 <= py_i < H and 0 <= px_i < W:
                    tw = 0.65 + 0.35 * math.sin(self.t * 3.5 + sb_i * 12.0)
                    px[py_i, px_i] += np.array([0.75, 0.85, 1.0], dtype=np.float32) * (sb_i * tw * 0.8)

        # Fast-scrolling 3D procedural terrain / clouds below horizon
        if vname == "canyon_run":
            self._draw_canyon_terrain(px, xr, yr, horizon_y, pal, energy)
        elif vname == "mach_clouds":
            self._draw_cloud_sea(px, xr, yr, horizon_y, pal, sky_hor, pad_env)
        else:
            self._draw_night_ridges(px, xr, yr, horizon_y, pal)

        # ------------------------------------------------------------------
        # 2. Wingtip Contrail Ribbons & Dogfight Flares/Tracers (Behind Jets)
        # ------------------------------------------------------------------
        focal = 1.65
        self._draw_contrails(px, xn, yn, px_scale, pal)

        if vname == "dogfight":
            self._draw_dogfight_fx(px, xn, yn, px_scale, focal)

        # ------------------------------------------------------------------
        # 3. 3D Projected Fighter Jets + Wingman / Bandit + Mach Diamonds!
        # ------------------------------------------------------------------
        # Depth buffer for clean 3D aircraft rendering
        zbuf = np.full((H, W), 1e6, dtype=np.float32)

        # Secondary jet first (farther from camera)
        if vname == "dogfight":
            bx, by, bz = self._bandit_world_pos()
            b_bank = -0.48 * math.cos(self.t * 0.82 + 0.7)
            b_pitch = -0.28 - 0.10 * math.sin(self.t * 1.15)
            b_yaw = 0.20 * math.cos(self.t * 0.82 + 0.7)
            bsx, bsy, _ = self._project_pt(bx, by, bz, focal)
            self._bandit_screen = (bsx, bsy)
            bandit_pal = {
                **pal,
                "jet_hull": _hex("#a67eb0"),
                "jet_wing": _hex("#825e8c"),
                "jet_tail": _hex("#e83a50"),
                "jet_canopy": _hex("#ff7a45"),
            }
            self._draw_fighter_jet(
                px, zbuf, xn, yn, px_scale, bandit_pal,
                pos=(bx, by, bz), pitch=b_pitch, yaw=b_yaw, roll=b_bank,
                scale=1.08, ab_level=0.68 + 0.25 * energy, vapor=0.0, focal=focal,
            )
        else:
            # Wingman cleanly separated in upper-right high-speed echelon formation!
            hx, hy, hz = self._hero_world_pos()
            wx = hx + 5.65 + 0.28 * math.sin(self.t * 0.7)
            wy = hy + 2.65 + 0.12 * math.cos(self.t * 1.1)
            wz = hz + 4.3
            w_tips = self._draw_fighter_jet(
                px, zbuf, xn, yn, px_scale, pal,
                pos=(wx, wy, wz),
                pitch=-0.31 - self._pitch * 0.45,
                yaw=0.06 * math.sin(self._bank),
                roll=self._bank * 0.86,
                scale=0.94,
                ab_level=self._ab_env * 0.68,
                vapor=self._vapor_env * 0.40,
                focal=focal,
            )
            if w_tips is not None:
                self._trail_wl.append(w_tips[0])
                self._trail_wr.append(w_tips[1])

        # Hero Supersonic Fighter Jet in sleek 3/4 Ace Combat chase angle!
        hx, hy, hz = self._hero_world_pos()
        # Subtle dark contrast halo directly behind hero jet so it pops sharply in ASCII & blocks
        hsx, hsy, _ = self._project_pt(hx, hy, hz, focal)
        h_dist = np.hypot((xn - hsx) * 0.75, (yn - hsy) * 1.15)
        px *= (1.0 - 0.34 * np.exp(-((h_dist / 0.48) ** 2)))[..., None]

        h_tips = self._draw_fighter_jet(
            px, zbuf, xn, yn, px_scale, pal,
            pos=(hx, hy, hz),
            pitch=-0.33 - self._pitch * 0.45,
            yaw=0.12 * math.sin(self._bank),
            roll=self._bank,
            scale=1.18,
            ab_level=self._ab_env,
            vapor=self._vapor_env,
            focal=focal,
        )
        if h_tips is not None:
            self._trail_hl.append(h_tips[0])
            self._trail_hr.append(h_tips[1])

        if vname != "dogfight":
            # Forward flight path marker screen position
            self._bandit_screen = (0.18 * math.sin(self._bank), horizon_y - 0.04)

        np.clip(px, 0.0, 1.0, out=px)
        return px

    # ----------------------------------------------------------------------
    # 3D Terrain / Cloudscape Variants
    # ----------------------------------------------------------------------
    def _draw_canyon_terrain(
        self,
        px: np.ndarray,
        xr: np.ndarray,
        yr: np.ndarray,
        horizon_y: float,
        pal: dict,
        energy: float,
    ) -> None:
        # Procedural backlit desert canyon walls & mesas rising above/below horizon
        dy = np.maximum(yr - horizon_y, 0.006)
        z = 2.4 / dy
        wz = z + self._dist * 0.45
        wx = xr * z * 0.72

        # Winding canyon channel centerline
        canyon_c = 2.6 * np.sin(wz * 0.065) + 1.3 * np.cos(wz * 0.031)
        dist_center = np.abs(wx - canyon_c)

        # Distant mesa silhouette ridge right along the horizon
        mesa_ridge_y = horizon_y - 0.09 * (
            0.5 + 0.5 * np.sin(xr * 4.2 + self._heading * 0.025) * np.cos(xr * 9.5 - 0.5)
        ) - 0.06 * np.clip(np.abs(xr) - 0.35, 0.0, 1.0)
        in_mesa = (yr >= mesa_ridge_y) & (yr <= horizon_y + 0.02)
        px[:] = np.where(
            in_mesa[..., None],
            _hex("#5a2d36") * 0.75 + pal["sky_hor"] * 0.35,
            px,
        )

        # Ground & canyon walls below horizon (deeper contrast so fighter pops in ASCII & blocks!)
        below = yr > horizon_y
        if np.any(below):
            fog = np.exp(-z * 0.028)
            sand_floor = _hex("#230f16")
            sand_wall = _hex("#572219")
            sand_rim = _hex("#c76e30")
            # Natural stepped mesa cliff ledges
            ledge1 = np.clip((dist_center - 1.8) * 0.75, 0.0, 1.0)
            ledge2 = np.clip((dist_center - 4.4) * 0.65, 0.0, 1.0)
            rock_var = 0.5 + 0.5 * np.sin(wx * 0.42 + wz * 0.09) * np.cos(wx * 0.25 - wz * 0.05)
            wall_shade = ledge1 * (0.50 + 0.45 * rock_var)
            rim_hl = (np.abs(dist_center - 2.4) < 0.42).astype(np.float32) * 0.40 + (
                np.abs(dist_center - 5.0) < 0.52
            ).astype(np.float32) * 0.48
            terrain = (
                sand_floor * (1.0 - ledge1[..., None])
                + sand_wall * wall_shade[..., None] * (0.72 + 0.32 * ledge2[..., None])
                + sand_rim * (rim_hl * (0.5 + 0.5 * rock_var))[..., None]
            )

            # Shimmering canyon river ribbon winding right down the center floor
            in_river = dist_center < 0.85
            river_glint = 0.5 + 0.5 * np.sin(wz * 0.75 + wx * 2.5)
            river_col = _hex("#164660") * 0.72 + pal["sun_halo"] * (0.34 + 0.20 * river_glint)[..., None]
            terrain = np.where(in_river[..., None], river_col, terrain)

            # Atmospheric sunset haze blend (restrained so aircraft pops sharply in ASCII)
            terrain = terrain * fog[..., None] + pal["sky_hor"] * (1.0 - fog)[..., None] * 0.62
            mask = below.astype(np.float32)[..., None]
            px[:] = px * (1.0 - mask) + terrain * mask

    def _draw_cloud_sea(
        self,
        px: np.ndarray,
        xr: np.ndarray,
        yr: np.ndarray,
        horizon_y: float,
        pal: dict,
        sky_hor: np.ndarray,
        pad_env: float,
    ) -> None:
        below = yr > horizon_y - 0.02
        if not np.any(below):
            return
        dy = np.maximum(yr - (horizon_y - 0.02), 0.008)
        z = 3.2 / dy
        wz = z + self._dist * 0.55
        wx = xr * z * 0.65

        # Multi-octave fast billowing 3D cloud deck
        c1 = np.sin(wx * 0.28 + wz * 0.09) * np.cos(wx * 0.19 - wz * 0.07)
        c2 = np.sin(wx * 0.62 - wz * 0.18 + 1.4) * np.cos(wx * 0.45 + wz * 0.13)
        puff = np.clip(0.52 + 0.36 * c1 + 0.22 * c2, 0.0, 1.0)
        fog = np.exp(-z * 0.020)

        c_trough = _hex("#1c1a4a")
        c_mid = _hex("#5c4b8f")
        c_crest = np.clip(sky_hor * 0.72 + _hex("#ffe4f0") * (0.38 + 0.22 * pad_env), 0.0, 1.0)

        p2 = (puff * puff)[..., None]
        cloud_col = c_trough * (1.0 - puff[..., None]) + c_mid * puff[..., None] * 0.6 + c_crest * p2 * 0.85
        cloud_col = cloud_col * fog[..., None] + sky_hor * (1.0 - fog)[..., None] * 0.90

        # Smooth feather into horizon
        edge_a = np.clip((yr - (horizon_y - 0.02)) / 0.06, 0.0, 1.0) * below
        a = edge_a[..., None]
        px[:] = px * (1.0 - a) + cloud_col * a

    def _draw_night_ridges(
        self,
        px: np.ndarray,
        xr: np.ndarray,
        yr: np.ndarray,
        horizon_y: float,
        pal: dict,
    ) -> None:
        # Distant moonlit alpine silhouette ridge
        ridge_y = horizon_y - 0.11 * np.abs(np.sin(xr * 3.1 + self._heading * 0.03)) - 0.05 * np.abs(np.cos(xr * 7.8))
        in_ridge = (yr >= ridge_y) & (yr <= horizon_y + 0.02)
        px[:] = np.where(in_ridge[..., None], _hex("#0a1428"), px)

        below = yr > horizon_y
        if not np.any(below):
            return
        dy = np.maximum(yr - horizon_y, 0.008)
        z = 2.8 / dy
        wz = z + self._dist * 0.50
        wx = xr * z * 0.70
        fog = np.exp(-z * 0.024)

        # Nocturnal moonlit mountain ridges & subtle tactical terrain contours
        elev = 0.5 + 0.35 * np.sin(wx * 0.32 + wz * 0.08) + 0.20 * np.cos(wx * 0.72 - wz * 0.14)
        contour = (np.abs(((elev * 6.0) % 1.0) - 0.5) < 0.07).astype(np.float32)
        ground = _hex("#081122") * (0.6 + 0.6 * elev[..., None]) + _hex("#22588c") * (contour * 0.25 + (elev ** 3) * 0.22)[..., None]
        ground = ground * fog[..., None] + pal["sky_hor"] * (1.0 - fog)[..., None] * 0.7
        m = below.astype(np.float32)[..., None]
        px[:] = px * (1.0 - m) + ground * m

    # ----------------------------------------------------------------------
    # Wingtip Contrails & Dogfight Flares / Tracers
    # ----------------------------------------------------------------------
    def _draw_contrails(
        self,
        px: np.ndarray,
        xn: np.ndarray,
        yn: np.ndarray,
        px_scale: float,
        pal: dict,
    ) -> None:
        H, W = px.shape[0], px.shape[1]
        trail_col = np.array([0.82, 0.92, 1.0], dtype=np.float32) * 0.75 + pal["rim"] * 0.25
        for trail, base_a in (
            (self._trail_hl, 0.52),
            (self._trail_hr, 0.52),
            (self._trail_wl, 0.34),
            (self._trail_wr, 0.34),
        ):
            n = len(trail)
            if n < 2:
                continue
            for i in range(n - 1):
                ax, ay = trail[i]
                bx, by = trail[i + 1]
                if max(abs(ax), abs(bx)) > self._aspect + 0.25:
                    continue
                if abs(ax - bx) > 0.6 or abs(ay - by) > 0.6:
                    continue
                frac = (i + 1) / float(n)
                rad = px_scale * (0.45 + 0.55 * frac)
                x0 = max(0, int(((min(ax, bx) - rad * 2.5) / self._aspect * 0.5 + 0.5) * W) - 1)
                x1 = min(W, int(((max(ax, bx) + rad * 2.5) / self._aspect * 0.5 + 0.5) * W) + 2)
                y0 = max(0, int(((min(ay, by) - rad * 2.5) * 0.5 + 0.5) * H) - 1)
                y1 = min(H, int(((max(ay, by) + rad * 2.5) * 0.5 + 0.5) * H) + 2)
                if x0 >= x1 or y0 >= y1:
                    continue
                d = _sd_capsule(xn[y0:y1, x0:x1], yn[y0:y1, x0:x1], ax, ay, bx, by, rad)
                px[y0:y1, x0:x1] += trail_col * (_aa(d, px_scale) * base_a * frac)[..., None]

    def _draw_dogfight_fx(
        self,
        px: np.ndarray,
        xn: np.ndarray,
        yn: np.ndarray,
        px_scale: float,
        focal: float,
    ) -> None:
        H, W = px.shape[0], px.shape[1]
        # Blazing golden decoy flares with smoke trails!
        for f in self._flares:
            if f.z < 1.2:
                continue
            sx, sy, _ = self._project_pt(f.x, f.y, f.z, focal)
            if abs(sx) > self._aspect + 0.2 or abs(sy) > 1.1:
                continue
            fade = max(0.0, 1.0 - f.age / f.life)
            rad = max(0.035, 0.42 / f.z)
            x0 = max(0, int(((sx - rad * 3.0) / self._aspect * 0.5 + 0.5) * W) - 2)
            x1 = min(W, int(((sx + rad * 3.0) / self._aspect * 0.5 + 0.5) * W) + 3)
            y0 = max(0, int(((sy - rad * 3.0) * 0.5 + 0.5) * H) - 2)
            y1 = min(H, int(((sy + rad * 3.0) * 0.5 + 0.5) * H) + 3)
            if x0 >= x1 or y0 >= y1:
                continue
            d = np.hypot(xn[y0:y1, x0:x1] - sx, yn[y0:y1, x0:x1] - sy)
            core = np.exp(-((d / (rad * 0.45)) ** 2))
            halo = np.exp(-((d / (rad * 1.8)) ** 2))
            px[y0:y1, x0:x1] += np.array([1.0, 0.72, 0.22], dtype=np.float32) * (halo * 0.85 * fade)[..., None]
            px[y0:y1, x0:x1] += np.array([1.0, 0.98, 0.90], dtype=np.float32) * (core * 1.15 * fade)[..., None]

        # Glowing autocannon tracer bursts!
        for tr in self._tracers:
            p0 = min(0.85, tr.age / 0.24)
            p1 = min(1.0, p0 + 0.28)
            ax, ay, _ = self._project_pt(
                tr.x0 + (tr.x1 - tr.x0) * p0,
                tr.y0 + (tr.y1 - tr.y0) * p0,
                tr.z0 + (tr.z1 - tr.z0) * p0,
                focal,
            )
            bx, by, _ = self._project_pt(
                tr.x0 + (tr.x1 - tr.x0) * p1,
                tr.y0 + (tr.y1 - tr.y0) * p1,
                tr.z0 + (tr.z1 - tr.z0) * p1,
                focal,
            )
            x0 = max(0, int(((min(ax, bx) - 0.04) / self._aspect * 0.5 + 0.5) * W) - 1)
            x1 = min(W, int(((max(ax, bx) + 0.04) / self._aspect * 0.5 + 0.5) * W) + 2)
            y0 = max(0, int(((min(ay, by) - 0.04) * 0.5 + 0.5) * H) - 1)
            y1 = min(H, int(((max(ay, by) + 0.04) * 0.5 + 0.5) * H) + 2)
            if x0 >= x1 or y0 >= y1:
                continue
            d = _sd_capsule(xn[y0:y1, x0:x1], yn[y0:y1, x0:x1], ax, ay, bx, by, px_scale * 0.55)
            px[y0:y1, x0:x1] += np.array([1.0, 0.84, 0.36], dtype=np.float32) * (_aa(d, px_scale) * 0.95)[..., None]

    # ----------------------------------------------------------------------
    # Vectorized 3D Fighter Jet Rasterizer + Mach Diamond Plumes + Vapor Cone
    # ----------------------------------------------------------------------
    def _draw_fighter_jet(
        self,
        px: np.ndarray,
        zbuf: np.ndarray,
        xn: np.ndarray,
        yn: np.ndarray,
        px_scale: float,
        pal: dict,
        *,
        pos: tuple[float, float, float],
        pitch: float,
        yaw: float,
        roll: float,
        scale: float,
        ab_level: float,
        vapor: float,
        focal: float,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        H, W = px.shape[0], px.shape[1]
        R = _rot_matrix(pitch, yaw, roll)
        tvec = np.array(pos, dtype=np.float32)

        # Transform all 3D mesh vertices in one vectorized op: (N, 3, 3)
        V = (_FIGHTER_TRIS * scale) @ R.T + tvec
        vz = V[..., 2]
        if float(vz.min()) < 0.5:
            return None

        # Project vertices to normalized screen coords
        inv_z = focal / vz
        sx = V[..., 0] * inv_z
        sy = -V[..., 1] * inv_z

        # Compute world-space face normals for crisp directional + rim lighting
        e1 = V[:, 1, :] - V[:, 0, :]
        e2 = V[:, 2, :] - V[:, 0, :]
        normals = np.cross(e1, e2)
        nlen = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(nlen, 1e-6)

        # Flip normal toward camera so thin double-sided wings/fins always light nicely
        centers = V.mean(axis=1)
        view_dir = -centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6)
        facing = np.sum(normals * view_dir, axis=1)
        normals = np.where((facing < 0.0)[:, None], -normals, normals)
        facing = np.abs(facing)

        sun_dir = pal["sun_dir"]
        sun_dir = sun_dir / np.linalg.norm(sun_dir)
        ndotl = np.clip(normals @ sun_dir, 0.0, 1.0)
        # Half-vector specular for glossy canopy & metallic titanium sheen
        half_v = sun_dir[None, :] + view_dir
        half_v = half_v / np.maximum(np.linalg.norm(half_v, axis=1, keepdims=True), 1e-6)
        spec = np.clip(np.sum(normals * half_v, axis=1), 0.0, 1.0) ** 14
        rim = (1.0 - np.clip(facing, 0.0, 1.0)) ** 2.2

        mat_colors = (
            pal["jet_hull"],
            pal["jet_wing"],
            pal["jet_belly"],
            pal["jet_canopy"],
            pal["jet_tail"],
        )

        # Rasterize each triangle strictly inside its tiny screen bounding box!
        for i in range(len(_FIGHTER_TRIS)):
            x0, x1, x2 = float(sx[i, 0]), float(sx[i, 1]), float(sx[i, 2])
            y0, y1, y2 = float(sy[i, 0]), float(sy[i, 1]), float(sy[i, 2])
            z0, z1, z2 = float(vz[i, 0]), float(vz[i, 1]), float(vz[i, 2])

            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if abs(area) < 1e-7:
                continue

            min_x = min(x0, x1, x2)
            max_x = max(x0, x1, x2)
            min_y = min(y0, y1, y2)
            max_y = max(y0, y1, y2)
            if max_x < -self._aspect or min_x > self._aspect or max_y < -1.0 or min_y > 1.0:
                continue

            bx0 = max(0, int((min_x / self._aspect * 0.5 + 0.5) * W) - 1)
            bx1 = min(W, int((max_x / self._aspect * 0.5 + 0.5) * W) + 2)
            by0 = max(0, int((min_y * 0.5 + 0.5) * H) - 1)
            by1 = min(H, int((max_y * 0.5 + 0.5) * H) + 2)
            if bx0 >= bx1 or by0 >= by1:
                continue

            gx = xn[by0:by1, bx0:bx1]
            gy = yn[by0:by1, bx0:bx1]
            inv_area = 1.0 / area
            w0 = ((x1 - gx) * (y2 - gy) - (y1 - gy) * (x2 - gx)) * inv_area
            w1 = ((x2 - gx) * (y0 - gy) - (y2 - gy) * (x0 - gx)) * inv_area
            w2 = 1.0 - w0 - w1

            # Tiny edge bias prevents hairline cracks between adjacent stealth facets
            inside = (w0 >= -0.025) & (w1 >= -0.025) & (w2 >= -0.025)
            if not np.any(inside):
                continue

            z_interp = w0 * z0 + w1 * z1 + w2 * z2
            sub_z = zbuf[by0:by1, bx0:bx1]
            vis = inside & (z_interp < sub_z)
            if not np.any(vis):
                continue

            mat = int(_FIGHTER_MATS[i])
            base_c = mat_colors[mat]
            diff = 0.34 + 0.66 * float(ndotl[i])
            sp_gain = 0.85 if mat == 3 else 0.25
            col = np.clip(
                base_c * diff
                + pal["rim"] * (float(rim[i]) * 0.38)
                + np.array([1.0, 0.98, 0.94], dtype=np.float32) * (float(spec[i]) * sp_gain),
                0.0,
                1.0,
            )
            sub_z[vis] = z_interp[vis]
            px[by0:by1, bx0:bx1][vis] = col

        # -- Glowing Wingtip Navigation Lights (Red Port / Green Starboard) --
        tip_l_w = np.array([-1.68 * scale, -0.02 * scale, -0.56 * scale], dtype=np.float32) @ R.T + tvec
        tip_r_w = np.array([1.68 * scale, -0.02 * scale, -0.56 * scale], dtype=np.float32) @ R.T + tvec
        tl_sx, tl_sy, tl_z = self._project_pt(float(tip_l_w[0]), float(tip_l_w[1]), float(tip_l_w[2]), focal)
        tr_sx, tr_sy, tr_z = self._project_pt(float(tip_r_w[0]), float(tip_r_w[1]), float(tip_r_w[2]), focal)
        for nsx, nsy, nz, ncol in (
            (tl_sx, tl_sy, tl_z, np.array([1.0, 0.20, 0.24], dtype=np.float32)),
            (tr_sx, tr_sy, tr_z, np.array([0.22, 1.0, 0.48], dtype=np.float32)),
        ):
            r_nav = max(0.018, 0.16 * scale / max(nz, 1.0))
            bx0 = max(0, int(((nsx - r_nav * 2.5) / self._aspect * 0.5 + 0.5) * W) - 1)
            bx1 = min(W, int(((nsx + r_nav * 2.5) / self._aspect * 0.5 + 0.5) * W) + 2)
            by0 = max(0, int(((nsy - r_nav * 2.5) * 0.5 + 0.5) * H) - 1)
            by1 = min(H, int(((nsy + r_nav * 2.5) * 0.5 + 0.5) * H) + 2)
            if bx0 < bx1 and by0 < by1:
                dn = np.hypot(xn[by0:by1, bx0:bx1] - nsx, yn[by0:by1, bx0:bx1] - nsy)
                px[by0:by1, bx0:bx1] += ncol * (np.exp(-((dn / r_nav) ** 2)) * 0.85)[..., None]

        # -- Twin Roaring Mach Diamond Afterburner Plumes (sleek, well above bottom HUD!) --
        plume_len = (0.52 + 0.68 * min(ab_level, 1.25)) * scale
        for side in (-1.0, 1.0):
            noz_w = np.array([side * 0.18 * scale, 0.00 * scale, -1.06 * scale], dtype=np.float32) @ R.T + tvec
            end_w = np.array([side * 0.18 * scale, 0.00 * scale, (-1.06 - plume_len) * scale], dtype=np.float32) @ R.T + tvec
            if float(noz_w[2]) < 0.6 or float(end_w[2]) < 0.5:
                continue
            ax, ay, az = self._project_pt(float(noz_w[0]), float(noz_w[1]), float(noz_w[2]), focal)
            bx, by, bz = self._project_pt(float(end_w[0]), float(end_w[1]), float(end_w[2]), focal)
            # Tight realistic supersonic exhaust diameter so fuselage & V-tails stay razor sharp!
            rad0 = max(0.016, 0.135 * scale * focal / max(az, 1.0))
            x0 = max(0, int(((min(ax, bx) - rad0 * 2.2) / self._aspect * 0.5 + 0.5) * W) - 2)
            x1 = min(W, int(((max(ax, bx) + rad0 * 2.2) / self._aspect * 0.5 + 0.5) * W) + 3)
            y0 = max(0, int(((min(ay, by) - rad0 * 2.2) * 0.5 + 0.5) * H) - 2)
            y1 = min(H, int(((max(ay, by) + rad0 * 2.2) * 0.5 + 0.5) * H) + 3)
            if x0 >= x1 or y0 >= y1:
                continue

            gx = xn[y0:y1, x0:x1]
            gy = yn[y0:y1, x0:x1]
            dx_p = bx - ax
            dy_p = by - ay
            len2 = dx_p * dx_p + dy_p * dy_p + 1e-6
            proj = ((gx - ax) * dx_p + (gy - ay) * dy_p) / len2
            in_span = (proj >= 0.02) & (proj <= 1.05)
            p_cl = np.clip(proj, 0.0, 1.0)
            px_c = ax + dx_p * p_cl
            py_c = ay + dy_p * p_cl
            perp = np.hypot(gx - px_c, gy - py_c)
            # Respect jet depth buffer so the tail fins stay cleanly in front of plumes!
            z_plume = az * (1.0 - p_cl) + bz * p_cl
            unoccluded = (z_plume <= zbuf[y0:y1, x0:x1] + 0.25)
            vis_mask = in_span & unoccluded

            cone_r = rad0 * (1.0 - 0.65 * p_cl)
            sheath = np.exp(-((perp / np.maximum(cone_r, 1e-4)) ** 2)) * (1.0 - p_cl * 0.85) * vis_mask
            # Crisp glowing Mach shock diamonds spaced cleanly down exhaust centerline!
            diamond_wave = np.maximum(0.0, np.cos((p_cl * 4.0 - 0.20) * math.tau)) ** 3
            core_r = cone_r * (0.34 + 0.28 * diamond_wave)
            diamonds = np.exp(-((perp / np.maximum(core_r, 1e-4)) ** 2)) * (0.28 + 0.95 * diamond_wave) * (1.0 - p_cl * 0.55) * vis_mask
            # Compact hot amber-white nozzle lip core
            noz_glow = np.exp(-((np.hypot(gx - ax, gy - ay) / (rad0 * 0.52)) ** 2)) * (az <= zbuf[y0:y1, x0:x1] + 0.35)

            gain = 0.62 + 0.52 * min(ab_level, 1.25)
            sub_px = px[y0:y1, x0:x1]
            sub_px += np.array([0.26, 0.54, 1.0], dtype=np.float32) * (sheath * gain * 0.78)[..., None]
            sub_px += np.array([1.0, 0.56, 0.14], dtype=np.float32) * (diamonds * gain * 1.05)[..., None]
            sub_px += np.array([1.0, 0.95, 0.86], dtype=np.float32) * ((diamonds * diamond_wave * 0.65 + noz_glow * 0.75) * gain)[..., None]

        # -- Subtle Translucent Prandtl-Glauert Vapor Cone Ring (Flashes on snare_env!) --
        if vapor > 0.08:
            vc_w = np.array([0.0, 0.04 * scale, -0.30 * scale], dtype=np.float32) @ R.T + tvec
            vsx, vsy, vz_c = self._project_pt(float(vc_w[0]), float(vc_w[1]), float(vc_w[2]), focal)
            rx_v = 1.05 * scale * focal / max(vz_c, 1.0)
            ry_v = 0.42 * scale * focal / max(vz_c, 1.0)
            x0 = max(0, int(((vsx - rx_v * 1.35) / self._aspect * 0.5 + 0.5) * W) - 2)
            x1 = min(W, int(((vsx + rx_v * 1.35) / self._aspect * 0.5 + 0.5) * W) + 3)
            y0 = max(0, int(((vsy - ry_v * 1.5) * 0.5 + 0.5) * H) - 2)
            y1 = min(H, int(((vsy + ry_v * 1.5) * 0.5 + 0.5) * H) + 3)
            if x0 < x1 and y0 < y1:
                gx = xn[y0:y1, x0:x1] - vsx
                gy = yn[y0:y1, x0:x1] - vsy
                cb, sb = math.cos(-roll), math.sin(-roll)
                vx_r = gx * cb - gy * sb
                vy_r = gx * sb + gy * cb
                er = np.hypot(vx_r / max(rx_v, 1e-4), vy_r / max(ry_v, 1e-4))
                ring = np.exp(-((er - 1.0) / 0.14) ** 2)
                px[y0:y1, x0:x1] += np.array([0.82, 0.95, 1.0], dtype=np.float32) * (ring * vapor * 0.36)[..., None]

        return (tl_sx, tl_sy), (tr_sx, tr_sy)

    # ----------------------------------------------------------------------
    # Authentic Glowing Fighter-Cockpit ASCII HUD Overlay
    # ----------------------------------------------------------------------
    def draw_overlay(self, cv, telem=None) -> None:
        w, h = cv.w, cv.h
        if w < 40 or h < 14:
            return
        pal = self._variant_palette()
        hud = pal["hud"]
        hi = pal["hud_hi"]
        dim = (hud[0] * 0.48, hud[1] * 0.48, hud[2] * 0.48)
        vname = self.variants[self.variant % len(self.variants)]

        # 1. Top Heading Compass Tape (row 2, below app top bar)
        cy_top = 2
        if w >= 48 and h >= 16:
            tape_w = min(38, w - 16)
            tx0 = (w - tape_w) // 2
            hdg = int(self._heading) % 360
            # Sliding compass string
            card = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}
            chars = ["·"] * tape_w
            deg_per_col = 3
            center_c = tape_w // 2
            for col in range(tape_w):
                d = (hdg + (col - center_c) * deg_per_col) % 360
                if d % 45 < deg_per_col:
                    lbl = card.get((d // 45) * 45, "")
                    for k, ch in enumerate(lbl):
                        if 0 <= col + k < tape_w:
                            chars[col + k] = ch
                elif d % 15 < deg_per_col:
                    chars[col] = "│"
            cv.text(tx0, cy_top, "".join(chars), dim)
            cv.put(w // 2, cy_top + 1, "▲", hud)
            hdg_box = f"[{hdg:03d}°]"
            cv.text(w // 2 - len(hdg_box) // 2, cy_top - 1 if cy_top > 1 else cy_top + 1, hdg_box, hud)

        # 2. Left Airspeed / Mach Tape & Right Altitude / G-Force Tape
        mid_y = h // 2
        kts = int(self._mach * 661.0)
        g_force = 1.0 + abs(math.sin(self._bank)) * 5.2 + self._ab_env * 0.6
        if w >= 56 and h >= 16:
            # Left Mach / KTS tape
            cv.text(2, mid_y - 2, f"M {self._mach:4.2f}", hi if self._mach > 2.0 else hud)
            cv.text(2, mid_y - 1, "┌──────", dim)
            cv.text(2, mid_y, f"│{kts:4d}kt", hud)
            cv.text(2, mid_y + 1, "└──────", dim)
            cv.text(2, mid_y + 2, f"AB {int(min(100, self._ab_env * 82)):3d}%", hi if self._ab_env > 0.85 else dim)

            # Right Altitude / G-load tape
            rx = w - 11
            alt = int(self._altitude)
            cv.text(rx, mid_y - 2, f"G  +{g_force:3.1f}", hi if g_force > 5.0 else hud)
            cv.text(rx, mid_y - 1, "──────┐", dim)
            cv.text(rx, mid_y, f"{alt:5d}ft│", hud)
            cv.text(rx, mid_y + 1, "──────┘", dim)
            mode_tag = "BVR LOCK" if vname == "dogfight" else ("LOW ALT" if vname == "canyon_run" else "SUPERSONIC")
            cv.text(max(2, w - len(mode_tag) - 2), mid_y + 2, mode_tag, hi if (vname == "dogfight" and self._reticle_pulse > 0.3) else dim)

        # 3. Flanking Pitch Ladder (keeps center fighter jet cleanly visible!)
        if w >= 72 and h >= 20:
            p_shift = int(self._pitch * 6.0)
            lx = w // 2 - 22
            rx = w // 2 + 16
            for deg, dy_row in ((10, -4), (0, 0), (-10, 4)):
                py = mid_y + dy_row + p_shift
                if 4 <= py <= h - 5:
                    bar_l = "━━━" if deg == 0 else "─ ─"
                    lbl = f"{deg:+03d}" if deg != 0 else " 00"
                    cv.text(lx, py, f"{lbl} {bar_l}", dim, alpha=0.80)
                    cv.text(rx, py, f"{bar_l} {lbl}", dim, alpha=0.80)

        # 4. Snare-Pulsing Target Reticle (tracks bandit in dogfight or flight vector!)
        tsx, tsy = self._bandit_screen
        rcx = int((tsx / max(self._aspect, 0.5) * 0.5 + 0.5) * (w - 1))
        rcy = int((tsy * 0.5 + 0.5) * (h - 1))
        rcx = max(5, min(w - 6, rcx))
        rcy = max(4, min(h - 5, rcy))
        pulse = self._reticle_pulse > 0.25
        rc = hi if (pulse or vname == "dogfight") else hud
        rw = 4 if pulse else 3
        rh = 2 if pulse else 1
        cv.put(rcx - rw, rcy - rh, "╭", rc)
        cv.put(rcx + rw, rcy - rh, "╮", rc)
        cv.put(rcx - rw, rcy + rh, "╰", rc)
        cv.put(rcx + rw, rcy + rh, "╯", rc)
        if vname == "dogfight":
            cv.put(rcx, rcy, "◇", hi if pulse else rc)
            if rcy - rh - 1 >= 3:
                lbl = "LOCK!" if pulse else "BANDIT"
                cv.text(rcx - len(lbl) // 2, rcy - rh - 1, lbl, hi if pulse else dim)
        elif pulse and rcy - rh - 1 >= 3:
            cv.text(rcx - 2, rcy - rh - 1, "MACH!", hi)

        # 5. Compact Bottom-Center HUD Spectrum Arc + Afterburner Badge
        if w >= 52 and h >= 16 and telem is not None:
            fft = getattr(telem, "fft_bands", None)
            if fft is not None and len(fft) >= 16:
                by = h - 3
                spec = "".join(_SPEC_BARS[min(7, max(0, int(float(fft[i]) * 7.99)))] for i in range(16))
                ab_lbl = " AB MAX " if self._ab_env > 0.85 else " THRUST "
                sx0 = w // 2 - 12
                cv.text(sx0, by, "[", dim)
                cv.text(sx0 + 1, by, spec, hud)
                cv.text(sx0 + 17, by, "]", dim)
                cv.text(sx0 + 18, by, ab_lbl, hi if self._ab_env > 0.85 else dim)
