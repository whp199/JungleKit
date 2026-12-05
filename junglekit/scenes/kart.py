# SPDX-License-Identifier: AGPL-3.0-or-later
"""Starlight Grand Prix — First-Person Mario Kart 64-inspired 3D race with Gemma, Neon & Claude.

Wave 2 endless forward-streaming procedural Grand Prix:
  - True seeded forward-streaming track generator (`StreamingTrack`) with generous fast
    straightaways (~48% of track), balanced LEFT and RIGHT sweeping curves, banked bends,
    S-chicanes, rolling hill crests with exact Z-buffer occlusion, and evolving landmarks!
  - Active slipstreaming, drafting ribbons, boost-pad drag duels, and wheel-to-wheel
    side-by-side overtaking across `#1ST`..`#4TH` against Gemma-chan, Neon-chan & Claude!
  - First-person player cockpit with painted cherry-red kart nose, turning fenders,
    rotating steering wheel & racing-gloved hands, and 3 nostalgic track variants:
      1. Starlight Rainbow Road
      2. Sunset Koopa Coast
      3. Royal Meadow Circuit
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .base import Scene
from ._characters import CLAUDE, GEMMA, NEON, draw_claude_3d, draw_gemma_3d, draw_neon_3d
from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FLAME,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WATER,
    MAT_WOOD,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_vignette,
    blit_semantic,
    draw_capsule_3d,
    draw_ellipsoid_3d,
    draw_line_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
    v3,
)
from .kart_world import (
    StreamingTrack,
    build_boost_pad_mesh,
    build_castle_mesh,
    build_constellations,
    build_gantry_mesh,
    build_item_box_mesh,
    build_kart_template,
    build_rock_arch_mesh,
    build_track_mesh,
)


# ---------------------------------------------------------------------------
# Helpers for fast vectorized cockpit SDFs
# ---------------------------------------------------------------------------
def _aa(dist: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(F32(0.5) - dist / F32(max(scale, 1e-4)), F32(0.0), F32(1.0))


def _sd_box(x: np.ndarray, y: np.ndarray, cx: float, cy: float, hx: float, hy: float, r: float = 0.0) -> np.ndarray:
    qx = np.abs(x - F32(cx)) - F32(max(hx - r, 1e-4))
    qy = np.abs(y - F32(cy)) - F32(max(hy - r, 1e-4))
    return np.hypot(np.maximum(qx, F32(0.0)), np.maximum(qy, F32(0.0))) + np.minimum(np.maximum(qx, qy), F32(0.0)) - F32(r)


def _sd_capsule(x: np.ndarray, y: np.ndarray, ax: float, ay: float, bx: float, by: float, r: float) -> np.ndarray:
    dx = F32(bx - ax)
    dy = F32(by - ay)
    denom = max(float(dx * dx + dy * dy), 1e-6)
    u = np.clip(((x - F32(ax)) * dx + (y - F32(ay)) * dy) / F32(denom), F32(0.0), F32(1.0))
    return np.hypot(x - (F32(ax) + u * dx), y - (F32(ay) + u * dy)) - F32(r)


# ---------------------------------------------------------------------------
# Precomputed module-level static templates (lightweight, < 200 KB)
# ---------------------------------------------------------------------------
_KART_TEMPLATES = {
    "gemma": build_kart_template("gemma"),
    "neon": build_kart_template("neon"),
    "claude": build_kart_template("claude"),
}
_CONSTELLATIONS = build_constellations()

# Pre-generated starry cosmos directions for Rainbow Road (~160 stars on unit sphere)
_STAR_RNG = np.random.default_rng(6464)
_STAR_DIRS = normalize3(_STAR_RNG.normal(0.0, 1.0, (160, 3)).astype(F32))
_STAR_PHASE = _STAR_RNG.uniform(0.0, math.tau, 160).astype(F32)
_STAR_SIZE = _STAR_RNG.uniform(0.55, 1.25, 160).astype(F32)
_STAR_COLS = np.array(
    [
        hex_rgb("#ffffff"),
        hex_rgb("#c4ebff"),
        hex_rgb("#ffe9b8"),
        hex_rgb("#ffc8f2"),
        hex_rgb("#9ee4ff"),
    ],
    F32,
)[_STAR_RNG.integers(0, 5, 160)]


@dataclass
class _RacerState:
    name: str
    s: float
    lat: float
    lat_vel: float
    speed: float
    lean: float
    drift_dir: float
    boost_t: float
    overtake_t: float
    draft_charge: float
    pref_lat: float
    pace_phase: float
    pace_freq: float
    pass_side: float


# Track-specific atmosphere & lighting presets
_TRACK_THEMES = {
    "rainbow_road": {
        "sky_top": hex_rgb("#030414"),
        "sky_mid": hex_rgb("#0b0828"),
        "sky_hor": hex_rgb("#1f124a"),
        "sky_low": hex_rgb("#060418"),
        "fog": hex_rgb("#10082c"),
        "fog_dist": 160.0,
        "light_dir": normalize3(v3(0.32, 0.78, -0.54)),
        "light_col": hex_rgb("#e8e0ff"),
        "amb_sky": hex_rgb("#483e82"),
        "amb_gnd": hex_rgb("#241b46"),
        "rim_base": hex_rgb("#68dcff"),
        "bloom_th": 0.84,
        "bloom_str": 0.24,
        "hud_accent": (0.45, 0.92, 1.0),
    },
    "koopa_coast": {
        "sky_top": hex_rgb("#221a4e"),
        "sky_mid": hex_rgb("#a6496e"),
        "sky_hor": hex_rgb("#ff9e58"),
        "sky_low": hex_rgb("#0e7d9e"),
        "fog": hex_rgb("#df936c"),
        "fog_dist": 160.0,
        "light_dir": normalize3(v3(0.60, 0.56, -0.55)),
        "light_col": hex_rgb("#ffdfb6"),
        "amb_sky": hex_rgb("#734f64"),
        "amb_gnd": hex_rgb("#354248"),
        "rim_base": hex_rgb("#ffae66"),
        "bloom_th": 0.84,
        "bloom_str": 0.22,
        "hud_accent": (1.0, 0.82, 0.36),
    },
    "royal_raceway": {
        "sky_top": hex_rgb("#2470dc"),
        "sky_mid": hex_rgb("#5cb2ff"),
        "sky_hor": hex_rgb("#c4ecff"),
        "sky_low": hex_rgb("#349646"),
        "fog": hex_rgb("#9bd6f5"),
        "fog_dist": 170.0,
        "light_dir": normalize3(v3(0.38, 0.78, -0.49)),
        "light_col": hex_rgb("#fff6e4"),
        "amb_sky": hex_rgb("#5a8ec4"),
        "amb_gnd": hex_rgb("#2e5834"),
        "rim_base": hex_rgb("#b0e4ff"),
        "bloom_th": 0.86,
        "bloom_str": 0.18,
        "hud_accent": (1.0, 0.88, 0.32),
    },
}


class KartScene(Scene):
    key = "kart"
    title = "Starlight Grand Prix"
    subtitle = "first-person kart race with Gemma, Neon & Claude"
    default_genre = "breakcore"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.28
    gamma = 0.92
    floor = 0.06
    edges = False
    variants = ("rainbow_road", "koopa_coast", "royal_raceway")
    variant_labels = ("Starlight Rainbow Road", "Sunset Koopa Coast", "Royal Meadow Circuit")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tracks: dict[str, StreamingTrack] = {}
        self._fb: FrameBuffer3D | None = None
        self._cam: Camera3D | None = None
        self._held = None
        self._cockpit_grid: tuple[int, int, int, np.ndarray, np.ndarray] | None = None

        # Player kart physics & active drafting / passing state
        self._player_s: float = 0.0
        self._player_lat: float = 0.0
        self._player_lat_v: float = 0.0
        self._player_speed: float = 31.0
        self._steer_angle: float = 0.0
        self._cam_roll: float = 0.0
        self._boost_t: float = 0.0
        self._overtake_t: float = 0.0
        self._draft_charge: float = 0.0
        self._draft_target_name: str | None = None
        self._pass_lane_bias: float = 0.0
        self._kick_jolt: float = 0.0
        self._snare_spark: float = 0.0
        self._fov_warp: float = 0.0
        self._place: int = 3
        self._lap: int = 1
        self._item_idx: int = 0
        self._item_flash: float = 0.0
        self._last_drop: bool = False

        self._racers: list[_RacerState] = []
        self._reset_race()

    def _get_track(self) -> StreamingTrack:
        vname = self.variants[self.variant % len(self.variants)]
        tr = self._tracks.get(vname)
        if tr is None:
            tr_seed = int(self.rng.integers(0, 1_000_000_000))
            tr = StreamingTrack(vname, seed=tr_seed)
            self._tracks[vname] = tr
        return tr

    def _reset_race(self) -> None:
        self._player_s = 8.0
        self._player_lat = 0.4
        self._player_lat_v = 0.0
        self._player_speed = 31.0
        self._steer_angle = 0.0
        self._cam_roll = 0.0
        self._boost_t = 0.0
        self._overtake_t = 0.0
        self._draft_charge = 0.0
        self._draft_target_name = None
        self._pass_lane_bias = 0.0
        self._kick_jolt = 0.0
        self._snare_spark = 0.0
        self._fov_warp = 0.0
        # Dynamic pack ready for immediate drafting & side-by-side straightaway passing!
        self._racers = [
            _RacerState("gemma", s=18.5, lat=-2.35, lat_vel=0.0, speed=31.0, lean=0.0, drift_dir=0.0,
                        boost_t=0.0, overtake_t=0.0, draft_charge=0.0, pref_lat=-2.35,
                        pace_phase=0.4, pace_freq=0.31, pass_side=-1.0),
            _RacerState("claude", s=14.8, lat=1.55, lat_vel=0.0, speed=30.6, lean=0.0, drift_dir=0.0,
                        boost_t=0.0, overtake_t=0.0, draft_charge=0.0, pref_lat=2.25,
                        pace_phase=2.5, pace_freq=0.27, pass_side=1.0),
            _RacerState("neon", s=24.0, lat=0.10, lat_vel=0.0, speed=31.2, lean=0.0, drift_dir=0.0,
                        boost_t=0.0, overtake_t=0.0, draft_charge=0.0, pref_lat=-0.10,
                        pace_phase=4.6, pace_freq=0.35, pass_side=1.0),
        ]
        self._place = 4
        self._lap = 1

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self) -> None:
        self._held = None

    def on_variant(self) -> None:
        self._held = None
        tr = self._get_track()
        tr.ensure_ahead(self._player_s, horizon=220.0)

    def resize(self, w: int, h: int) -> None:
        self._held = None
        self._cockpit_grid = None

    def on_exit(self) -> None:
        self._held = None
        self._cockpit_grid = None
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._cam = None
        self._tracks.clear()

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 36 or self.h < 16:
            return None
        cx0 = int(self.w * 0.28)
        cy0 = int(self.h * 0.45)
        return (cx0, cy0, max(16, int(self.w * 0.44)), max(6, int(self.h * 0.50)))

    # -- race physics, active slipstreaming & wheel-to-wheel passing -------
    def update(self, dt: float, telem=None) -> None:
        dt = max(0.0, min(float(dt), 0.1))
        self.t += dt

        track = self._get_track()
        track.ensure_ahead(self._player_s, horizon=225.0)

        kick_env = float(np.clip(getattr(telem, "kick_env", 0.25), 0.0, 1.2)) if telem else 0.25
        snare_env = float(np.clip(getattr(telem, "snare_env", 0.20), 0.0, 1.2)) if telem else 0.20
        sub_env = float(np.clip(getattr(telem, "sub_env", 0.30), 0.0, 1.2)) if telem else 0.30
        energy = float(np.clip(getattr(telem, "energy", 0.50), 0.0, 1.2)) if telem else 0.50
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        is_breakdown = bool(getattr(telem, "is_breakdown", False)) if telem else False

        self._kick_jolt = max(self._kick_jolt * math.exp(-dt * 15.0), kick_env)
        self._snare_spark = max(self._snare_spark * math.exp(-dt * 9.0), snare_env)
        self._boost_t = max(0.0, self._boost_t - dt)
        self._overtake_t = max(0.0, self._overtake_t - dt)
        self._item_flash = max(0.0, self._item_flash - dt * 1.4)

        # Musical drop onset triggers a thrilling mini-turbo overtake burst!
        if is_drop and not self._last_drop and self.t > 2.5:
            self._overtake_t = max(self._overtake_t, 1.45)
        self._last_drop = is_drop

        # Check player crossing boost pads & `?` item rows
        for ps, plat, pw, plen in track.boost_pads:
            if abs(ps - self._player_s) < plen * 0.55 and abs(self._player_lat - plat) < pw * 1.05:
                self._boost_t = max(self._boost_t, 1.35)
        for is_s, _ in track.item_rows:
            if abs(is_s - self._player_s) < 1.45:
                if self._item_flash <= 0.1:
                    self._item_idx = (self._item_idx + 1) % 4
                    self._item_flash = 1.0

        # Sample road ahead to know whether we're on a straightaway or curving left/right!
        _, _, _, _, curv_now, bank_now = track.sample(self._player_s)
        _, _, _, _, curv_ahead, _ = track.sample(self._player_s + 15.0)
        on_straight = abs(curv_now) < 0.004 and abs(curv_ahead) < 0.005

        # --- Active Player Slipstreaming & Overtake Target Detection ---
        lead_rival = None
        best_dz = 15.5
        for r in self._racers:
            dz = r.s - self._player_s
            if 2.4 < dz < best_dz:
                best_dz = dz
                lead_rival = r

        self._draft_target_name = None
        if lead_rival is not None and self._overtake_t <= 0.0:
            # Tuck smoothly behind leading rival to catch their slipstream wake!
            dlat = abs(lead_rival.lat - self._player_lat)
            if dlat < 2.25 and best_dz < 14.0:
                self._draft_target_name = lead_rival.name
                charge_rate = 0.85 if on_straight else 0.52
                self._draft_charge = min(1.0, self._draft_charge + dt * charge_rate)
                if self._draft_charge >= 0.85:
                    # Launch dramatic SLIPSTREAM OVERTAKE into the open adjacent lane!
                    self._overtake_t = 2.15
                    self._draft_charge = 0.0
                    # Choose wider open side of track to pass cleanly alongside rival
                    if lead_rival.lat >= 0.2:
                        self._pass_lane_bias = max(-3.1, lead_rival.lat - 2.85)
                    else:
                        self._pass_lane_bias = min(3.1, lead_rival.lat + 2.85)
            else:
                self._draft_charge = max(0.0, self._draft_charge - dt * 0.45)
        else:
            self._draft_charge = max(0.0, self._draft_charge - dt * 0.55)

        # Player speed: balanced Mario Kart pace + exciting boost & slipstream overtake surges (never runs away solo!)
        base_cruise = 26.5 if is_breakdown else (30.0 + 5.0 * energy + 2.2 * sub_env)
        surge_v = 0.0
        if self._boost_t > 0.0:
            surge_v += 6.2
        if self._overtake_t > 0.0:
            surge_v += 5.8
        if self._draft_target_name is not None:
            surge_v += 2.4 * self._draft_charge
        if is_drop:
            surge_v += 1.6
        ahead_now = sum(1 for r in self._racers if r.s > self._player_s + 0.2)
        if ahead_now == 0:
            # In #1ST place, ease pace slightly so drafting rivals stay locked in wheel-to-wheel battle!
            surge_v = min(surge_v, 1.5) - 3.6

        target_spd = min(46.0, base_cruise + surge_v)
        self._player_speed += (target_spd - self._player_speed) * min(1.0, dt * 4.8)
        self._player_s += self._player_speed * dt
        self._lap = (int(self._player_s / track.lap_length) % 3) + 1

        fov_target = (
            0.16 * energy
            + 0.20 * sub_env
            + (0.22 if is_drop else 0.0)
            + (0.48 if self._boost_t > 0.0 else 0.0)
            + (0.34 if self._overtake_t > 0.0 else 0.0)
        )
        self._fov_warp += (fov_target - self._fov_warp) * min(1.0, dt * 7.0)

        # Player steering lane target: apex on curves, draft behind rival or pull out wide to overtake!
        if self._overtake_t > 0.0:
            want_lat = self._pass_lane_bias
        elif lead_rival is not None and on_straight and self._draft_charge < 0.85 and best_dz < 14.0:
            # Pull into leading rival's slipstream wake to draft!
            want_lat = lead_rival.lat * 0.85
        elif not on_straight:
            # Hug inside apex of left/right curves (curv>0 right -> positive lat, curv<0 left -> negative lat!)
            want_lat = max(-2.6, min(2.6, curv_ahead * 115.0))
        else:
            # Aim smoothly toward upcoming boost pad if one is right ahead on the straight!
            want_lat = 0.75 * math.sin(self.t * 0.55)
            for ps, plat, _, _ in track.boost_pads:
                if 4.0 < ps - self._player_s < 32.0:
                    want_lat = plat
                    break

        # Strict side-by-side non-collision lane clearance whenever passing/being passed!
        for r in self._racers:
            dz_r = r.s - self._player_s
            if -3.6 < dz_r < 4.4 and abs(r.lat - want_lat) < 2.45:
                push = 1.0 if (self._player_lat >= r.lat) else -1.0
                if abs(r.lat + push * 2.65) > 3.4:
                    push = -push
                want_lat = max(-3.3, min(3.3, r.lat + push * 2.65))

        lat_acc = (want_lat - self._player_lat) * 14.5 - self._player_lat_v * 6.2
        self._player_lat_v += lat_acc * dt
        self._player_lat = max(-3.4, min(3.4, self._player_lat + self._player_lat_v * dt))

        # Steering wheel cleanly reflects REAL track curvature (0 on straights, LEFT on left bends, RIGHT on right bends!)
        # plus crisp lane-change counter-steer when pulling out to pass!
        steer_target = max(-0.76, min(0.76, curv_ahead * 30.0 + self._player_lat_v * 0.13))
        self._steer_angle += (steer_target - self._steer_angle) * min(1.0, dt * 7.8)

        roll_target = max(-0.17, min(0.17, bank_now * 0.68 - self._steer_angle * 0.09))
        self._cam_roll += (roll_target - self._cam_roll) * min(1.0, dt * 6.8)

        # --- Active Competitive Companion AI (Real Passing, Drafting & Pack Rubber-Banding!) ---
        for idx, r in enumerate(self._racers):
            r.boost_t = max(0.0, r.boost_t - dt)
            r.overtake_t = max(0.0, r.overtake_t - dt)

            # Check companion hitting boost pads
            for ps, plat, pw, plen in track.boost_pads:
                if abs(ps - r.s) < plen * 0.55 and abs(r.lat - plat) < pw * 1.05:
                    r.boost_t = max(r.boost_t, 1.15)

            dz_p = r.s - self._player_s
            _, _, _, _, r_curv, _ = track.sample(r.s + 10.0)

            # Individual racing rhythm + genuine lead battles!
            # Each companion cycles organically between surging to lead (dz +8..+19) and battling wheel-to-wheel (-5..+6)
            rhythm = math.sin(self.t * r.pace_freq + r.pace_phase) + 0.45 * math.cos(self.t * (r.pace_freq * 1.73) + r.pace_phase)
            desired_spd = base_cruise + 3.4 * rhythm

            # Companion boost pad & corner mini-turbo surges
            if r.boost_t > 0.0:
                desired_spd += 7.5
            if abs(r_curv) > 0.012:
                r.draft_charge = min(1.0, r.draft_charge + dt * 0.45)
            elif r.draft_charge > 0.65:
                r.overtake_t = max(r.overtake_t, 1.35)
                r.draft_charge = 0.0
            if r.overtake_t > 0.0:
                desired_spd += 4.5

            # Keep pack thrillingly tight while allowing clean passes across #1ST..#4TH!
            if dz_p < -1.8:
                desired_spd += min(15.0, (-dz_p - 1.5) * 2.6 + 6.0)
                if dz_p < -5.5:
                    desired_spd += 6.5
            elif dz_p > 15.0:
                desired_spd -= min(10.0, (dz_p - 15.0) * 1.35)
            if ahead_now == 0 and dz_p > -6.0:
                desired_spd += 6.0

            r.speed += (desired_spd - r.speed) * min(1.0, dt * 4.5)
            r.speed = max(20.0, min(52.0, r.speed))
            r.s += r.speed * dt

            # Smart overtaking lane selection (spread cleanly across track, pull wide when passing player!)
            r_want_lat = r.pref_lat * 0.72 + 1.35 * math.sin(self.t * (0.48 + 0.11 * idx) + r.pace_phase) + r_curv * 58.0

            # Avoid player's lane cleanly whenever side-by-side (-4.5 < dz < 5.0)
            dz_now = r.s - self._player_s
            if -4.8 < dz_now < 5.2:
                if abs(r_want_lat - self._player_lat) < 2.65:
                    side = r.pass_side
                    cand = self._player_lat + side * 2.85
                    if abs(cand) > 3.65:
                        side = -side
                        cand = self._player_lat + side * 2.85
                    r_want_lat = max(-3.65, min(3.65, cand))

            # Anti-overlap separation between companions
            for j, other in enumerate(self._racers):
                if j == idx:
                    continue
                if abs(r.s - other.s) < 5.2:
                    dlat = r_want_lat - other.lat
                    if abs(dlat) < 2.65:
                        r_want_lat += (2.75 - abs(dlat)) * (1.0 if dlat >= 0.0 else -1.0)

            r_want_lat = max(-3.7, min(3.7, r_want_lat))
            la = (r_want_lat - r.lat) * 11.5 - r.lat_vel * 5.2
            r.lat_vel += la * dt
            r.lat = max(-3.75, min(3.75, r.lat + r.lat_vel * dt))

            lean_t = max(-0.26, min(0.26, -r_curv * 14.0 - r.lat_vel * 0.08))
            r.lean += (lean_t - r.lean) * min(1.0, dt * 8.0)
            r.drift_dir = float(np.clip(r_curv * 48.0 + r.lat_vel * 0.22, -1.0, 1.0))

        # Live race position `#1ST`..`#4TH` computed strictly from real track progress `s`!
        ahead_count = sum(1 for r in self._racers if r.s > self._player_s + 0.25)
        self._place = 1 + ahead_count

    # -- rendering pipeline ------------------------------------------------
    def _ensure_buffers(self, W: int, H: int) -> tuple[FrameBuffer3D, Camera3D]:
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        if self._cam is None:
            self._cam = Camera3D(W=W, H=H, fov_deg=56.0, near=0.25)
        return self._fb, self._cam

    def _render_frame_3d(self, W: int, H: int, telem) -> FrameBuffer3D:
        fb, cam = self._ensure_buffers(W, H)
        track = self._get_track()
        track.ensure_ahead(self._player_s, horizon=225.0)
        vname = track.variant
        theme = _TRACK_THEMES[vname]

        kick_env = float(np.clip(getattr(telem, "kick_env", 0.25), 0.0, 1.2)) if telem else 0.25
        snare_env = float(np.clip(getattr(telem, "snare_env", 0.20), 0.0, 1.2)) if telem else 0.20
        energy = float(np.clip(getattr(telem, "energy", 0.50), 0.0, 1.2)) if telem else 0.50
        beat_phase = float(getattr(telem, "beat_phase", 0.0)) if telem else 0.0
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        fft_bands = getattr(telem, "fft_bands", None) if telem else None
        if fft_bands is None or len(fft_bands) == 0:
            fft_bands = np.full(16, 0.35, F32)

        # Camera-relative exact float64 origin -> ZERO float32 jitter even after hours of driving!
        origin = track.sample_pos64(self._player_s)

        # 1. Sweeping Driver's-Seat First-Person Camera!
        p_pos, _, p_right, p_up, _, _ = track.sample(self._player_s, origin)
        jounce = 0.040 * self._kick_jolt + 0.015 * math.sin(self.t * 28.0) * (1.0 if (self._boost_t > 0.0 or self._overtake_t > 0.0) else 0.25)
        cam_pos = p_pos + p_right * F32(self._player_lat) + p_up * F32(1.90 + jounce)

        a_pos, _, a_right, a_up, _, _ = track.sample(self._player_s + 24.0, origin)
        cam_target = a_pos + a_right * F32(self._player_lat * 0.45) + a_up * F32(1.42)
        fov = 56.0 + 11.5 * self._fov_warp
        cam.update(pos=cam_pos, target=cam_target, up=(0.0, 1.0, 0.0), fov_deg=fov, roll=self._cam_roll, W=W, H=H)

        # 2. Sky Backdrop, Ringed Planet/Constellations, Ocean Sunset, or Bluebird Meadow Vista
        fb.clear(mat=MAT_SKY)
        self._draw_sky(fb, cam, vname, theme, energy, kick_env)

        light_dir = theme["light_dir"]
        light_col = theme["light_col"]
        amb_sky = theme["amb_sky"]
        amb_gnd = theme["amb_gnd"]
        fog_col = theme["fog"]
        fog_dist = theme["fog_dist"]

        # 3. Endless Procedural Track Ribbon, Curbs & Evolving Flanking Terrain/Beach/Ocean
        r_verts, r_tris, r_cols, r_mats, r_em = build_track_mesh(
            track, self._player_s, origin, self.t, fft_bands, energy, kick_env
        )
        rasterize_triangles(
            fb, cam, r_verts, r_tris, r_cols,
            mat_ids=r_mats, emissive=r_em,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            fog_col=fog_col, fog_dist=fog_dist,
            cull_back=(vname != "rainbow_road"),
            spec_strength=0.12,
        )

        # 4. Streamed Landmarks & Props (Castles, Rock Arches, Gantries, Boost Pads, `?` Boxes, Trees)
        self._draw_landmarks_and_props(fb, cam, track, origin, theme, beat_phase, energy, kick_env)

        # 5. All 3 AI Companions in Crisp 3D Karts + Slipstream Ribbons + Drift Sparks & Flames!
        self._draw_companion_karts(fb, cam, track, origin, theme, energy, kick_env, snare_env, is_drop)

        # 6. First-Person Cockpit (Painted Kart Nose, Steering Wheel & Gloved Hands!)
        self._draw_cockpit_and_speed_fx(fb, vname, theme, energy, kick_env, is_drop)

        # 7. Crisp StasisKit Bloom, Filmic Tonemapping & Vignette
        rgb = add_bloom(fb.rgb, threshold=theme["bloom_th"], strength=theme["bloom_str"], radius=2)
        rgb = tonemap_soft(rgb, exposure=1.02)
        rgb = apply_vignette(rgb, strength=0.16)
        fb.rgb[:] = rgb
        return fb

    # ----------------------------------------------------------------------
    # Sky, Ringed Planet, Constellations, Sunset Ocean & Bluebird Meadow Vista
    # ----------------------------------------------------------------------
    def _draw_sky(self, fb: FrameBuffer3D, cam: Camera3D, vname: str, theme: dict, energy: float, kick_env: float) -> None:
        rx, ry, rz = cam.ray_dirs()

        up_t = np.clip(ry * F32(1.85), F32(0.0), F32(1.0))
        lo_t = np.clip(-ry * F32(3.5), F32(0.0), F32(1.0))
        t1 = np.clip(up_t * F32(2.0), F32(0.0), F32(1.0))[..., None]
        t2 = np.clip((up_t - F32(0.5)) * F32(2.0), F32(0.0), F32(1.0))[..., None]
        sky_up = np.where(
            up_t[..., None] < F32(0.5),
            theme["sky_hor"] * (F32(1.0) - t1) + theme["sky_mid"] * t1,
            theme["sky_mid"] * (F32(1.0) - t2) + theme["sky_top"] * t2,
        )
        sky = np.where(
            ry[..., None] >= F32(0.0),
            sky_up,
            theme["sky_hor"] * (F32(1.0) - lo_t[..., None]) + theme["sky_low"] * lo_t[..., None],
        )

        if vname == "rainbow_road":
            az = np.arctan2(rx, rz)
            neb1 = np.exp(-np.square((ry - F32(0.16) * np.sin(az * F32(2.0) + F32(0.8))) / F32(0.24)))
            neb2 = np.exp(-np.square((ry + F32(0.18) * np.cos(az * F32(3.0) - F32(0.5))) / F32(0.20)))
            sky = sky + hex_rgb("#481d82") * (neb1 * F32(0.24 + 0.12 * energy))[..., None]
            sky = sky + hex_rgb("#104d78") * (neb2 * F32(0.20 + 0.10 * energy))[..., None]
            fb.rgb[:] = sky

            stamper = fb.get_stamper()
            star_pts = cam.pos[None, :] + _STAR_DIRS * F32(240.0)
            sx, sy, sd, ok = cam.project(star_pts)
            if ok.any():
                idx = np.flatnonzero(ok)
                tw = (0.55 + 0.45 * np.sin(self.t * 3.2 + _STAR_PHASE[idx])).astype(F32)
                cols = _STAR_COLS[idx] * (tw * F32(0.85 + 0.22 * kick_env))[:, None]
                stamper.soft_splat(fb, sx[idx], sy[idx], sd[idx], _STAR_SIZE[idx], cols, additive=True, mat_id=MAT_STAR, depth_test=False)

            # Giant glowing StasisKit-inspired Ringed Saturn Planet
            planet_dir = normalize3(cam.fwd * F32(0.84) + cam.right * F32(0.36) + np.array([0.0, 0.30, 0.0], F32))
            planet_pos = cam.pos + planet_dir * F32(185.0)
            p_sx, p_sy, p_d, p_ok = cam.project(planet_pos)
            if bool(p_ok):
                pr_px = float(cam.pixel_radius(14.5, p_d))
                stamper.soft_splat(fb, p_sx, p_sy, p_d, max(4.0, pr_px * 1.75), hex_rgb("#5434b8") * F32(0.38), additive=True, mat_id=MAT_SKY, depth_test=False)
                ring_a = np.linspace(0.0, math.tau, 44, endpoint=False, dtype=F32)
                r_right = normalize3(cam.right * F32(0.92) + cam.up * F32(0.38))
                r_back = normalize3(cam.fwd * F32(0.85) - cam.up * F32(0.52))
                ring_pts, ring_cols = [], []
                for rr, rc in ((22.0, hex_rgb("#ffd678")), (26.5, hex_rgb("#78e8ff")), (30.8, hex_rgb("#df84ff"))):
                    pts_r = planet_pos[None, :] + (np.cos(ring_a)[:, None] * r_right[None, :] + np.sin(ring_a)[:, None] * r_back[None, :]) * F32(rr)
                    ring_pts.append(pts_r)
                    ring_cols.append(np.broadcast_to(rc.reshape(1, 3), (len(ring_a), 3)))
                r_all = np.concatenate(ring_pts, axis=0)
                rc_all = np.concatenate(ring_cols, axis=0)
                rsx, rsy, rsd, rok = cam.project(r_all)
                back_m = rok & (rsd >= p_d)
                front_m = rok & (rsd < p_d)
                if back_m.any():
                    stamper.soft_splat(fb, rsx[back_m], rsy[back_m], rsd[back_m], np.full(int(back_m.sum()), max(1.0, pr_px * 0.13), F32), rc_all[back_m] * F32(0.50), additive=True, mat_id=MAT_GLOW, depth_test=False)

                p_light = normalize3(-cam.fwd * F32(0.6) - cam.right * F32(0.5) + cam.up * F32(0.6))
                draw_ellipsoid_3d(
                    fb, cam, planet_pos, 13.5, hex_rgb("#6c82e8"),
                    mat_id=MAT_GLOW, light_dir=p_light,
                    light_col=hex_rgb("#ffecc8"), amb_sky=hex_rgb("#322870"), amb_gnd=hex_rgb("#1c1444"),
                    emissive=0.22, rim_color=hex_rgb("#78e8ff"), rim_strength=0.45,
                )
                fb.zbuf[fb.zbuf > F32(150.0)] = F32(1e6)

                if front_m.any():
                    stamper.soft_splat(fb, rsx[front_m], rsy[front_m], rsd[front_m], np.full(int(front_m.sum()), max(1.1, pr_px * 0.14), F32), rc_all[front_m] * F32(0.72), additive=True, mat_id=MAT_GLOW, depth_test=False)

            # Giant glowing MK64-style Neon Constellations (skipping Saturn overlap zone)
            for da, db, dstars, ccol in _CONSTELLATIONS:
                c_dir = normalize3(dstars.mean(axis=0))
                if float(np.dot(c_dir, planet_dir)) > 0.90:
                    continue
                pa = cam.pos[None, :] + da * F32(210.0)
                pb = cam.pos[None, :] + db * F32(210.0)
                ps = cam.pos[None, :] + dstars * F32(210.0)
                pulse = F32(0.68 + 0.28 * math.sin(self.t * 2.2) + 0.18 * kick_env)
                draw_line_3d(fb, cam, pa, pb, ccol * pulse, width_px=1.15, mat_id=MAT_STAR, additive=True, glow=0.45)
                csx, csy, csd, cok = cam.project(ps)
                if cok.any():
                    ci = np.flatnonzero(cok)
                    stamper.soft_splat(fb, csx[ci], csy[ci], csd[ci], np.full(len(ci), 1.5, F32), np.broadcast_to((ccol * F32(1.0)).reshape(1, 3), (len(ci), 3)), additive=True, mat_id=MAT_STAR, depth_test=False)

        elif vname == "koopa_coast":
            sun_dir = normalize3(cam.fwd * F32(0.84) + cam.right * F32(0.28) + np.array([0.0, 0.20, 0.0], F32))
            sd = rx * sun_dir[0] + ry * sun_dir[1] + rz * sun_dir[2]
            sun_ang = np.arccos(np.clip(sd, F32(-1.0), F32(1.0)))
            sun_halo = np.exp(-np.square(sun_ang / F32(0.28))) * F32(0.50 + 0.12 * energy)
            sun_disc = np.clip((F32(0.082) - sun_ang) * F32(75.0), F32(0.0), F32(1.0)) * (ry > F32(-0.015))
            sky = sky + hex_rgb("#ffb85c") * sun_halo[..., None]
            sky = sky * (F32(1.0) - sun_disc[..., None]) + hex_rgb("#fff4cc") * (sun_disc * F32(1.15))[..., None]

            ocean_m = ry < F32(0.0)
            if ocean_m.any():
                depth_t = np.clip(-ry * F32(4.2), F32(0.0), F32(1.0))[..., None]
                sea_far = hex_rgb("#26b8c4")
                sea_near = hex_rgb("#0d7c9c")
                sea_col = sea_far * (F32(1.0) - depth_t) + sea_near * depth_t
                az_diff = np.abs(np.arctan2(rx, rz) - math.atan2(float(sun_dir[0]), float(sun_dir[2])))
                az_diff = np.minimum(az_diff, F32(math.tau) - az_diff)
                shimmer = np.exp(-np.square(az_diff / F32(0.18))) * np.exp(-np.square((ry + F32(0.07)) / F32(0.16)))
                wave_rip = F32(0.5) + F32(0.5) * np.sin(F32(36.0) / np.maximum(-ry, F32(0.018)) - F32(self.t * 4.2))
                foam_line = np.clip((wave_rip - F32(0.82)) * F32(5.0), F32(0.0), F32(1.0)) * np.clip(-ry * F32(6.0), F32(0.0), F32(1.0))
                sea_col = sea_col + hex_rgb("#9ef4ff") * (foam_line * F32(0.28))[..., None]
                sea_col = sea_col + hex_rgb("#ffd680") * (shimmer * wave_rip * F32(0.68))[..., None]
                sky = np.where(ocean_m[..., None], sea_col, sky)

            az = np.arctan2(rx, rz)
            cb = np.exp(-np.square((ry - F32(0.22)) / F32(0.10))) * (ry > F32(0.02))
            cw = np.clip(np.sin(az * F32(5.0) + F32(self.t * 0.08)) * np.cos(az * F32(9.0) - ry * F32(12.0)) * F32(0.5) + F32(0.32), F32(0.0), F32(1.0))
            sky = sky + hex_rgb("#ffc89e") * (cb * cw * F32(0.28))[..., None]
            fb.rgb[:] = sky
            fb.matbuf[ocean_m] = U8(MAT_WATER)

        else:
            az = np.arctan2(rx, rz)
            cloud_band = np.exp(-np.square((ry - F32(0.24)) / F32(0.14))) * (ry > F32(0.04))
            c1 = np.sin(az * F32(4.0) + F32(self.t * 0.05)) * np.cos(az * F32(7.0) + F32(0.9))
            c2 = np.sin(az * F32(11.0) - ry * F32(14.0) + F32(1.5)) * F32(0.45)
            puff = np.clip((c1 + c2 - F32(0.10)) * F32(1.45), F32(0.0), F32(1.0)) * cloud_band
            sky = sky * (F32(1.0) - puff[..., None] * F32(0.65)) + hex_rgb("#ffffff") * (puff * F32(0.72))[..., None]

            hill_far = F32(0.075) + F32(0.042) * np.sin(az * F32(4.0) + F32(0.6)) + F32(0.020) * np.cos(az * F32(9.0))
            hill_near = F32(0.032) + F32(0.025) * np.sin(az * F32(6.0) - F32(0.8)) + F32(0.012) * np.cos(az * F32(13.0))
            in_far = ry < hill_far
            in_near = ry < hill_near
            if in_far.any():
                c_far = hex_rgb("#54b472") * F32(0.75) + theme["sky_hor"] * F32(0.25)
                sky = np.where(in_far[..., None], c_far, sky)
            if in_near.any():
                shade_g = np.clip(F32(0.95) + ry * F32(1.7), F32(0.58), F32(0.96))[..., None]
                c_near = hex_rgb("#2fa044") * shade_g
                sky = np.where(in_near[..., None], c_near, sky)
            fb.rgb[:] = sky
            fb.matbuf[in_near] = U8(MAT_TERRAIN)

    # ----------------------------------------------------------------------
    # Streamed Landmarks & Props (Castles, Rock Arches, Gantries, Boost Pads, `?` Boxes, Trees)
    # ----------------------------------------------------------------------
    def _draw_landmarks_and_props(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        track: StreamingTrack,
        origin: np.ndarray,
        theme: dict,
        beat_phase: float,
        energy: float,
        kick_env: float,
    ) -> None:
        s_cam = self._player_s
        light_dir = theme["light_dir"]
        light_col = theme["light_col"]
        amb_sky = theme["amb_sky"]
        amb_gnd = theme["amb_gnd"]
        fog_col = theme["fog"]
        fog_dist = theme["fog_dist"]

        verts_b, tris_b, cols_b, mats_b, em_b = [], [], [], [], []
        vb = 0

        def push_mesh(v, t_i, c, m, e):
            nonlocal vb
            verts_b.append(v)
            tris_b.append(t_i + vb)
            cols_b.append(c)
            mats_b.append(m)
            em_b.append(e)
            vb += len(v)

        # 1. Streamed Fairytale Princess Castles overlooking Royal Raceway hills!
        if track.variant == "royal_raceway":
            for c_s, c_pos64, c_sc in track.castles:
                if -20.0 < (c_s - s_cam) < 195.0:
                    c_rel = (c_pos64 - origin).astype(F32)
                    sx_c, _, cz, cok = cam.project(c_rel)
                    if bool(cok) and 20.0 < float(cz) < 220.0 and -40.0 < float(sx_c) < fb.W + 40.0:
                        push_mesh(*build_castle_mesh(c_rel, scale=c_sc))

        # 2. Checkered Start/Finish & Sector Checkpoint Gantries
        for gs in track.gantries:
            dz = gs - s_cam
            if 1.0 < dz < 145.0:
                gpos, gfwd, gright, gup, _, _ = track.sample(gs, origin)
                push_mesh(*build_gantry_mesh(gpos, gfwd, gright, gup, track.half_w, track.variant, self.t))

        # 3. Koopa Coast Dramatic 3D Sandstone Rock Arches
        for rs in track.rock_arches:
            dz = rs - s_cam
            if 1.0 < dz < 145.0:
                rpos, rfwd, rright, rup, _, _ = track.sample(rs, origin)
                push_mesh(*build_rock_arch_mesh(rpos, rfwd, rright, rup, track.half_w))

        # 4. Glowing Animated Chevron Turbo Boost Pads
        for ps, plat, pw, plen in track.boost_pads:
            dz = ps - s_cam
            if 1.0 < dz < 120.0:
                bpos, bfwd, bright, bup, _, _ = track.sample(ps, origin)
                push_mesh(*build_boost_pad_mesh(bpos, bfwd, bright, bup, plat, pw, plen, self.t, beat_phase))

        # 5. Roadside Curve Chevron Signs
        for ss, slat, _ in track.signs:
            dz = ss - s_cam
            if 2.0 < dz < 105.0:
                spos, _, sright, sup, _, _ = track.sample(ss, origin)
                base = spos + sright * F32(slat)
                top = base + sup * F32(2.40)
                col_board = hex_rgb("#f0c82e") if track.variant != "rainbow_road" else hex_rgb("#36e0f5")
                col_acc = hex_rgb("#e52e38") if track.variant != "rainbow_road" else hex_rgb("#f040b8")
                w_b, h_b = F32(0.88), F32(0.68)
                c_b = base + sup * F32(1.90)
                v_s = np.array(
                    [
                        c_b - sright * w_b - sup * h_b,
                        c_b + sright * w_b - sup * h_b,
                        c_b + sright * w_b + sup * h_b,
                        c_b - sright * w_b + sup * h_b,
                        base - sright * F32(0.10),
                        base + sright * F32(0.10),
                        top + sright * F32(0.10),
                        top - sright * F32(0.10),
                    ],
                    F32,
                )
                t_s = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], I32)
                c_s = np.array([col_board, col_acc, hex_rgb("#cfd6e2"), hex_rgb("#cfd6e2")], F32)
                m_s = np.array([MAT_GLOW, MAT_GLOW, MAT_METAL, MAT_METAL], U8)
                e_s = np.array([col_board * F32(0.28), col_acc * F32(0.32), np.zeros(3, F32), np.zeros(3, F32)], F32)
                push_mesh(v_s, t_s, c_s, m_s, e_s)

        if verts_b:
            rasterize_triangles(
                fb, cam,
                np.concatenate(verts_b, axis=0),
                np.concatenate(tris_b, axis=0),
                np.concatenate(cols_b, axis=0),
                mat_ids=np.concatenate(mats_b, axis=0),
                emissive=np.concatenate(em_b, axis=0),
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                fog_col=fog_col, fog_dist=fog_dist, cull_back=False, spec_strength=0.20,
            )

        # 6. Hovering Rotating Translucent Iridescent `?` Item Boxes!
        ib_v, ib_t, ib_c, ib_m, ib_e = [], [], [], [], []
        ib_vb = 0
        q_centers = []
        for idx_r, (is_s, lats) in enumerate(track.item_rows):
            dz = is_s - s_cam
            if 5.0 < dz < 105.0:
                ipos, _, iright, iup, _, _ = track.sample(is_s, origin)
                for j, lat in enumerate(lats):
                    bob = 1.08 + 0.14 * math.sin(self.t * 4.2 + idx_r + j * 1.1)
                    cen = ipos + iright * F32(lat) + iup * F32(bob)
                    v_i, t_i, c_i, m_i, e_i = build_item_box_mesh(cen, self.t, idx_r * 1.3 + j * 0.9)
                    ib_v.append(v_i)
                    ib_t.append(t_i + ib_vb)
                    ib_c.append(c_i)
                    ib_m.append(m_i)
                    ib_e.append(e_i)
                    ib_vb += len(v_i)
                    q_centers.append(cen)

        if ib_v:
            rasterize_triangles(
                fb, cam,
                np.concatenate(ib_v, axis=0),
                np.concatenate(ib_t, axis=0),
                np.concatenate(ib_c, axis=0),
                mat_ids=np.concatenate(ib_m, axis=0),
                emissive=np.concatenate(ib_e, axis=0),
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                fog_col=fog_col, fog_dist=fog_dist, cull_back=True, alpha=0.68, spec_strength=0.45,
            )
            qc = np.array(q_centers, F32)
            qsx, qsy, qsd, qok = cam.project(qc)
            if qok.any():
                qi = np.flatnonzero(qok)
                qr = cam.pixel_radius(0.24, qsd[qi])
                qcol = np.broadcast_to(hex_rgb("#fff4a3").reshape(1, 3) * F32(0.85), (len(qi), 3))
                fb.get_stamper().soft_splat(fb, qsx[qi], qsy[qi], qsd[qi] - F32(0.15), qr, qcol, additive=True, mat_id=MAT_GLOW, depth_test=True)

        # 7. Roadside 3D Trees & Rainbow Road Floating Starlight Posts
        stamper = fb.get_stamper()
        if track.variant == "rainbow_road":
            star_pts, star_cols = [], []
            base_k = int(math.floor(s_cam / 6.5))
            for k in range(22):
                ps = (base_k + k) * 6.5
                dz = ps - s_cam
                if 2.0 < dz < 130.0:
                    p0, _, pr, pu, _, _ = track.sample(ps, origin)
                    bob = 1.45 + 0.22 * math.sin(self.t * 3.5 + (base_k + k) * 0.8)
                    for side in (-1.0, 1.0):
                        pos_s = p0 + pr * F32(side * (track.half_w + track.curb_w + 0.55)) + pu * F32(bob)
                        star_pts.append(pos_s)
                        star_cols.append(hex_rgb("#ffd652") if (((base_k + k) + (0 if side < 0 else 1)) & 1) == 0 else hex_rgb("#4ce8ff"))
            if star_pts:
                sp = np.array(star_pts, F32)
                sc = np.array(star_cols, F32) * F32(0.75 + 0.25 * kick_env)
                ssx, ssy, ssd, sok = cam.project(sp)
                if sok.any():
                    si = np.flatnonzero(sok)
                    sr = cam.pixel_radius(0.36, ssd[si])
                    stamper.soft_splat(fb, ssx[si], ssy[si], ssd[si], sr, sc[si], additive=True, mat_id=MAT_STAR, depth_test=True)
        else:
            fol_pts, fol_r, fol_cols = [], [], []
            trunk_col = hex_rgb("#8c5c38") if track.variant == "koopa_coast" else hex_rgb("#6b4630")
            sea_y_rel = float(-origin[1])
            for idx_t, (ts, tlat, tsc, tstyle) in enumerate(track.trees):
                dz = ts - s_cam
                if not (2.8 < dz < 115.0):
                    continue
                tpos, _, tright, _, _, _ = track.sample(ts, origin)
                base = tpos + tright * F32(tlat)
                if track.variant == "koopa_coast":
                    base = np.array([base[0], max(sea_y_rel + 0.30, float(base[1]) - 0.5), base[2]], F32)
                sway = 0.24 * math.sin(self.t * 2.1 + ts * 0.25) * tsc
                if tstyle == 0:
                    mid = base + np.array([sway * 0.4, 2.6 * tsc, 0.0], F32) + tright * F32(0.42 * tsc * (-1.0 if tlat > 0 else 1.0))
                    top = base + np.array([sway, 5.2 * tsc, 0.0], F32) + tright * F32(0.95 * tsc * (-1.0 if tlat > 0 else 1.0))
                    if dz < 68.0:
                        draw_capsule_3d(fb, cam, base, mid, 0.27 * tsc, trunk_col, r1=0.21 * tsc, mat_id=MAT_WOOD, light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd)
                        draw_capsule_3d(fb, cam, mid, top, 0.21 * tsc, trunk_col, r1=0.15 * tsc, mat_id=MAT_WOOD, light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd)
                    for fi in range(6):
                        fa = fi * math.tau / 6.0 + ts * 0.3
                        fx, fz = math.cos(fa), math.sin(fa)
                        for step, rad_f, dy_f, shade in ((0.75, 0.70, 0.35, 1.04), (1.55, 0.64, 0.14, 0.94), (2.25, 0.50, -0.36, 0.80)):
                            fol_pts.append(top + np.array([fx * step * tsc, dy_f * tsc, fz * step * tsc], F32))
                            fol_r.append(rad_f * tsc)
                            fc = hex_rgb("#38be52") * F32(shade)
                            fol_cols.append(fc * F32(0.84) + hex_rgb("#ffb45c") * F32(0.16 * shade))
                else:
                    top = base + np.array([sway * 0.5, 3.6 * tsc, 0.0], F32)
                    if dz < 64.0:
                        draw_capsule_3d(fb, cam, base, top, 0.30 * tsc, trunk_col, r1=0.19 * tsc, mat_id=MAT_WOOD, light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd)
                    c_hi = hex_rgb("#ffbad6") if tstyle == 1 else hex_rgb("#4ed058")
                    c_lo = hex_rgb("#e87fa8") if tstyle == 1 else hex_rgb("#2a8e3a")
                    offsets = (
                        (0.0, 1.25, 0.0, 1.32, 1.0),
                        (-0.92, 0.45, 0.38, 1.10, 0.82),
                        (0.92, 0.52, -0.35, 1.12, 0.88),
                        (0.24, 0.40, 0.88, 1.02, 0.76),
                        (-0.28, 0.55, -0.84, 1.04, 0.92),
                    )
                    for ox, oy, oz, rr, sh in offsets:
                        fol_pts.append(top + np.array([ox * tsc, oy * tsc, oz * tsc], F32))
                        fol_r.append(rr * tsc)
                        fol_cols.append(c_lo * F32(1.0 - sh * 0.55) + c_hi * F32(sh * 0.55 + 0.32))

            if fol_pts:
                fp_a = np.array(fol_pts, F32)
                fr_a = np.array(fol_r, F32)
                fc_a = np.array(fol_cols, F32)
                fsx, fsy, fsd, fok = cam.project(fp_a)
                if fok.any():
                    fi = np.flatnonzero(fok)
                    ft = F32(1.0) - np.exp(-np.power(fsd[fi] / F32(fog_dist), F32(1.45)))
                    fc_f = fc_a[fi] + (fog_col[None, :] - fc_a[fi]) * ft[:, None]
                    pr = cam.pixel_radius(fr_a[fi], fsd[fi])
                    stamper.stamp_discs(fb, fsx[fi], fsy[fi], fsd[fi], pr, fc_f, mat_id=MAT_FOLIAGE, dome=0.28)

            if track.variant == "royal_raceway":
                p_pts = []
                for k in range(18):
                    pz = 4.5 + ((k * 3.4 - self.t * 12.0) % 40.0)
                    px_o = 5.4 * math.sin(k * 2.3 + self.t * 1.4)
                    py_o = 1.1 + 2.4 * (0.5 + 0.5 * math.cos(k * 1.7 + self.t * 2.1))
                    p_pos, _, pr, pu, _, _ = track.sample(s_cam + pz, origin)
                    p_pts.append(p_pos + pr * F32(px_o) + pu * F32(py_o))
                pp = np.array(p_pts, F32)
                psx, psy, psd, pok = cam.project(pp)
                if pok.any():
                    pi = np.flatnonzero(pok)
                    stamper.soft_splat(fb, psx[pi], psy[pi], psd[pi], np.full(len(pi), 0.85, F32), np.broadcast_to(hex_rgb("#ffc4dc").reshape(1, 3), (len(pi), 3)), additive=False, mat_id=MAT_GLOW, depth_test=True)

    # ----------------------------------------------------------------------
    # All 3 Companion 3D Karts, Drivers, Slipstream Ribbons, Sparks & Flames!
    # ----------------------------------------------------------------------
    def _draw_companion_karts(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        track: StreamingTrack,
        origin: np.ndarray,
        theme: dict,
        energy: float,
        kick_env: float,
        snare_env: float,
        is_drop: bool,
    ) -> None:
        light_dir = theme["light_dir"]
        light_col = theme["light_col"]
        amb_sky = theme["amb_sky"]
        amb_gnd = theme["amb_gnd"]
        fog_col = theme["fog"]
        fog_dist = theme["fog_dist"]
        stamper = fb.get_stamper()

        # Render karts down to `dz > 1.95` so side-by-side overtakes sweep right past
        # the front fenders cleanly without near-plane giant-limb clipping!
        visible_racers = []
        for r in self._racers:
            dz = r.s - self._player_s
            if 1.95 < dz < 110.0:
                visible_racers.append((dz, r))
        visible_racers.sort(key=lambda pair: pair[0], reverse=True)

        sh_v, sh_t, sh_c, sh_m = [], [], [], []
        sh_vb = 0
        kt_v, kt_t, kt_c, kt_m, kt_e = [], [], [], [], []
        kt_vb = 0
        racer_frames = []

        for dz, r in visible_racers:
            tpos, tfwd, tright, tup, _, _ = track.sample(r.s, origin)
            bounce = 0.04 * math.sin(self.t * 16.0 + r.pace_phase) + 0.03 * kick_env
            kpos = tpos + tright * F32(r.lat) + tup * F32(0.04 + bounce)

            slip = F32(r.drift_dir * 0.22)
            cs, ss = F32(math.cos(float(slip))), F32(math.sin(float(slip)))
            kfwd = normalize3(tfwd * cs + tright * ss)
            kright = normalize3(np.cross(kfwd, tup))
            kup = normalize3(np.cross(kright, kfwd))

            cl, sl = F32(math.cos(r.lean)), F32(math.sin(r.lean))
            kright_l = normalize3(kright * cl + kup * sl)
            kup_l = normalize3(np.cross(kright_l, kfwd))

            R_kart = np.stack((-kright_l, kup_l, kfwd), axis=1).astype(F32)

            # Grounded contact drop shadow
            s_base = tpos + tright * F32(r.lat) + tup * F32(0.045)
            R_flat = np.stack((-kright, tup, kfwd), axis=1).astype(F32)
            sv = np.array([[-1.18, 0.0, -1.42], [1.18, 0.0, -1.42], [1.18, 0.0, 1.48], [-1.18, 0.0, 1.48]], F32)
            sh_v.append((sv @ R_flat.T) + s_base)
            sh_t.append(np.array([[0, 2, 1], [0, 3, 2]], I32) + sh_vb)
            sh_col = hex_rgb("#060710")
            sh_c.append(np.stack((sh_col, sh_col), axis=0))
            sh_m.append(np.full(2, U8(MAT_ROAD), U8))
            sh_vb += 4

            tv, tt, tc, tm, te = _KART_TEMPLATES[r.name]
            kt_v.append((tv @ R_kart.T) + kpos)
            kt_t.append(tt + kt_vb)
            kt_c.append(tc)
            kt_m.append(tm)
            kt_e.append(te)
            kt_vb += len(tv)

            racer_frames.append((dz, r, kpos, kfwd, kright_l, kup_l, R_kart))

        if sh_v:
            rasterize_triangles(
                fb, cam,
                np.concatenate(sh_v, axis=0),
                np.concatenate(sh_t, axis=0),
                np.concatenate(sh_c, axis=0),
                mat_ids=np.concatenate(sh_m, axis=0),
                light_dir=light_dir, light_col=v3(0.0, 0.0, 0.0),
                amb_sky=v3(1.0, 1.0, 1.0), amb_gnd=v3(1.0, 1.0, 1.0),
                cull_back=False, alpha=0.62, spec_strength=0.0,
            )

        # Neon-chan's sleek cyan & magenta underglow pool beneath her hover-kart
        for dz, r, kpos, _, kright_l, kup_l, _ in racer_frames:
            if r.name == "neon":
                ug_l = kpos + kright_l * F32(0.58) + kup_l * F32(0.09)
                ug_r = kpos - kright_l * F32(0.58) + kup_l * F32(0.09)
                for upos, ucol in ((ug_l, NEON["cyan"]), (ug_r, NEON["pink"])):
                    sx, sy, sd, ok = cam.project(upos)
                    if bool(ok):
                        stamper.soft_splat(fb, sx, sy, sd, cam.pixel_radius(0.72, sd), ucol * F32(0.34 + 0.16 * energy), additive=True, mat_id=MAT_GLOW, depth_test=True)

        if kt_v:
            rasterize_triangles(
                fb, cam,
                np.concatenate(kt_v, axis=0),
                np.concatenate(kt_t, axis=0),
                np.concatenate(kt_c, axis=0),
                mat_ids=np.concatenate(kt_m, axis=0),
                emissive=np.concatenate(kt_e, axis=0),
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                fog_col=fog_col, fog_dist=fog_dist, cull_back=True, spec_strength=0.32, spec_power=26.0,
            )

        # Companion drivers + active slipstream wind ribbons + drift sparks + exhaust flames!
        for dz, r, kpos, kfwd, kright_l, kup_l, _ in racer_frames:
            kart_yaw = math.atan2(float(kfwd[0]), float(kfwd[2]))
            kart_pitch = -math.asin(max(-0.75, min(0.75, float(kfwd[1]))))
            hair_sway = r.drift_dir * 0.50 + 0.22 * math.sin(self.t * 8.5 + r.pace_phase)
            bob = 0.035 * math.sin(self.t * 11.0 + r.pace_phase) + 0.03 * kick_env

            seat_pos = kpos + kup_l * F32(0.26) - kfwd * F32(0.06)

            if r.name == "gemma":
                # Gemma glances back cheekily when close or being overtaken!
                cheeky = (dz < 6.0) or (math.sin(self.t * 1.15) > 0.30)
                glance_yaw = (0.72 if r.lat < self._player_lat else -0.72) * (0.85 if dz < 6.0 else 0.55 * math.sin(self.t * 1.7)) if cheeky else 0.0
                arm_r = "wave" if (dz < 5.5) else ("cheer" if is_drop else "steer")
                expr = "wink" if cheeky else ("hype" if is_drop else "smug")
                draw_gemma_3d(
                    fb, cam, seat_pos,
                    yaw=kart_yaw + glance_yaw, pitch=kart_pitch, roll=r.lean,
                    scale=1.32, outfit="kart", expr=expr,
                    arm_l="steer", arm_r=arm_r,
                    head_bob=bob, hair_sway=hair_sway,
                    light_dir=light_dir, t=self.t, seated=True,
                )
            elif r.name == "neon":
                expr = "happy" if (is_drop or r.overtake_t > 0.0) else "focused"
                draw_neon_3d(
                    fb, cam, seat_pos,
                    yaw=kart_yaw, pitch=kart_pitch, roll=r.lean * 1.12,
                    scale=1.30, outfit="kart", expr=expr,
                    arm_l="steer", arm_r="steer",
                    head_bob=bob * 0.7, hair_sway=hair_sway * 1.15,
                    light_dir=light_dir, t=self.t, seated=True,
                )
            else:
                claude_seat = kpos + kup_l * F32(0.22) - kfwd * F32(0.10)
                being_passed = (self._overtake_t > 0.0 and dz < 5.5)
                c_yaw = kart_yaw + ((0.62 if r.lat < self._player_lat else -0.62) if being_passed else 0.45 * math.sin(self.t * 1.3 + 0.8))
                c_expr = "sweat" if being_passed else ("focused" if r.overtake_t > 0.0 else "happy")
                draw_claude_3d(
                    fb, cam, claude_seat,
                    yaw=c_yaw, pitch=kart_pitch, roll=r.lean,
                    scale=1.32, pulse=min(0.65, max(kick_env * 0.55, 0.5 if r.boost_t > 0.0 else 0.0)),
                    energy=min(0.85, energy), light_dir=light_dir, t=self.t,
                    visor=False, expr=c_expr,
                    stick_body=True, seated=True,
                    arm_l="steer", arm_r="wave" if (r.boost_t > 0.2 and not being_passed) else "steer",
                    sweat=0.65 if being_passed else 0.0,
                )

            # Active Slipstream Drafting Ribbons streaming off the leading rival right toward player!
            if self._draft_target_name == r.name and self._draft_charge > 0.15 and 3.0 < dz < 14.5:
                rib_col = hex_rgb("#96f2ff") * F32(0.45 + 0.45 * self._draft_charge)
                pa_l, pb_l = [], []
                for side in (-1.0, 1.0):
                    anchor = kpos + kright_l * F32(side * 0.82) - kfwd * F32(1.05) + kup_l * F32(0.82)
                    p_end = cam.pos + cam.right * F32(side * 0.65) - cam.up * F32(0.55) + cam.fwd * F32(1.2)
                    for seg in range(3):
                        u0 = ((self.t * 2.8 + seg * 0.33) % 1.0)
                        u1 = min(1.0, u0 + 0.24)
                        wob = math.sin(self.t * 14.0 + seg * 2.0 + side) * 0.14
                        q0 = anchor * F32(1.0 - u0) + p_end * F32(u0) + kup_l * F32(wob)
                        q1 = anchor * F32(1.0 - u1) + p_end * F32(u1) + kup_l * F32(-wob)
                        pa_l.append(q0)
                        pb_l.append(q1)
                draw_line_3d(fb, cam, np.array(pa_l, F32), np.array(pb_l, F32), rib_col, width_px=1.0, mat_id=MAT_GLOW, additive=True, glow=0.35)

            # Crisp N64 Blue & Orange Mini-Turbo Drift Sparks spraying outward in curves & on snares
            spark_lvl = max(abs(r.drift_dir) * 0.82, snare_env * 0.72, 0.50 if is_drop else 0.0)
            if spark_lvl > 0.34 and dz < 42.0:
                hot_orange = (spark_lvl > 0.65) or (snare_env > 0.50)
                s_col = hex_rgb("#ff8a20") if hot_orange else hex_rgb("#24c8ff")
                if r.name == "claude":
                    s_col = hex_rgb("#ffbc48") if hot_orange else hex_rgb("#f07438")
                sp_a, sp_b = [], []
                for side in (-1.0, 1.0):
                    wheel_base = kpos + kright_l * F32(side * 1.04) - kfwd * F32(0.88) + kup_l * F32(0.14)
                    for k in range(3):
                        ang = 0.68 + k * 0.28 + 0.22 * math.sin(self.t * 28.0 + k * 2.1 + side + r.pace_phase)
                        slen = (0.36 + 0.44 * spark_lvl) * (0.65 + 0.35 * ((self.t * 7.0 + k * 0.37) % 1.0))
                        out_dir = -kfwd * F32(math.cos(ang) * 0.65) + kright_l * F32(side * math.sin(ang)) + kup_l * F32(0.24 + 0.18 * k)
                        sp_a.append(wheel_base)
                        sp_b.append(wheel_base + out_dir * F32(slen))
                draw_line_3d(fb, cam, np.array(sp_a, F32), np.array(sp_b, F32), s_col * F32(0.72), width_px=0.95, mat_id=MAT_FLAME, additive=True, glow=0.35)

            # Compact Twin Exhaust Boost Flames
            flame_lvl = max(kick_env * 0.75, 0.88 if (r.boost_t > 0.0 or r.overtake_t > 0.0) else 0.0, 0.52 if is_drop else 0.0)
            if flame_lvl > 0.36 and dz < 46.0:
                if r.name == "neon":
                    f_cols = (NEON["cyan"], NEON["pink"])
                elif r.name == "claude":
                    f_cols = (hex_rgb("#ffa838"), hex_rgb("#f06828"))
                else:
                    f_cols = (hex_rgb("#34d8ff"), hex_rgb("#ff9828"))
                for si, side in enumerate((-1.0, 1.0)):
                    ex_p = kpos + kright_l * F32(side * 0.30) - kfwd * F32(1.40) + kup_l * F32(0.56)
                    flen = (0.32 + 0.48 * flame_lvl) * (0.85 + 0.18 * math.sin(self.t * 42.0 + side + r.pace_phase))
                    ex_tip = ex_p - kfwd * F32(flen)
                    fc = f_cols[si]
                    draw_line_3d(fb, cam, ex_p, ex_tip, fc * F32(0.72), width_px=1.35, mat_id=MAT_FLAME, additive=True, glow=0.40)
                    fsx, fsy, fsd, fok = cam.project(ex_p - kfwd * F32(0.14))
                    if bool(fok):
                        stamper.soft_splat(fb, fsx, fsy, fsd, cam.pixel_radius(0.19 * flame_lvl, fsd), fc * F32(0.45), additive=True, mat_id=MAT_FLAME, depth_test=True)

    # ----------------------------------------------------------------------
    # First-Person Player Kart Cockpit (Painted Nose, Rotating Steering Wheel & Gloved Hands!)
    # ----------------------------------------------------------------------
    def _ensure_cockpit_grid(self, H: int, W: int):
        y0 = max(0, int(H * 0.54))
        if self._cockpit_grid is None or self._cockpit_grid[0] != H or self._cockpit_grid[1] != W or self._cockpit_grid[2] != y0:
            xs = np.arange(W, dtype=F32) + F32(0.5)
            ys = np.arange(y0, H, dtype=F32) + F32(0.5)
            gy, gx = np.meshgrid(ys, xs, indexing="ij")
            self._cockpit_grid = (H, W, y0, gx, gy)
        return self._cockpit_grid

    def _draw_cockpit_and_speed_fx(
        self,
        fb: FrameBuffer3D,
        vname: str,
        theme: dict,
        energy: float,
        kick_env: float,
        is_drop: bool,
    ) -> None:
        H, W = fb.H, fb.W
        if H < 10 or W < 12:
            return

        # Periphery-Only Speed-Warp Edge Streaks & Turbo Edge Glow
        boost_fx = max(
            1.0 if self._boost_t > 0.0 else 0.0,
            0.85 if self._overtake_t > 0.0 else 0.0,
            0.65 if is_drop else 0.0,
            kick_env * 0.42,
        )
        if boost_fx > 0.40 and W >= 36 and H >= 18:
            cx_s, cy_s = W * 0.5, H * 0.42
            streak_col = hex_rgb("#68f0ff") if (vname == "rainbow_road" or self._overtake_t > 0.0) else hex_rgb("#ffe082")
            for k in range(10):
                side = -1.0 if (k % 2 == 0) else 1.0
                ang = (0.12 + 0.16 * ((k // 2) % 5)) * (1.0 if (k % 4 < 2) else -1.0)
                prog = (self.t * (3.8 + 0.45 * (k % 3)) + k * 0.31) % 1.0
                r0 = (0.40 + 0.14 * prog) * W
                r1 = r0 + (0.06 + 0.06 * boost_fx) * W
                ax = cx_s + side * math.cos(ang) * r0
                ay = cy_s + math.sin(ang) * r0 * 0.44
                bx = cx_s + side * math.cos(ang) * r1
                by = cy_s + math.sin(ang) * r1 * 0.44
                if ay > H * 0.72 and by > H * 0.72:
                    continue
                x0 = max(0, int(min(ax, bx)) - 1)
                x1 = min(W, int(max(ax, bx)) + 2)
                y0 = max(0, int(min(ay, by)) - 1)
                y1 = min(H, int(max(ay, by)) + 2)
                if x0 >= x1 or y0 >= y1:
                    continue
                lx = np.arange(x0, x1, dtype=F32)[None, :] + F32(0.5)
                ly = np.arange(y0, y1, dtype=F32)[:, None] + F32(0.5)
                d = _sd_capsule(lx, ly, ax, ay, bx, by, 0.48)
                a = _aa(d, 0.85) * F32((boost_fx - 0.35) * 0.55 * (1.0 - prog * 0.35))
                fb.rgb[y0:y1, x0:x1] += streak_col * a[..., None]

            if boost_fx > 0.55:
                edge_w = max(2, W // 10)
                ex = np.linspace(1.0, 0.0, edge_w, dtype=F32)[None, :]
                ey = np.linspace(0.0, 1.0, H, dtype=F32)[:, None]
                glow_m = (ex * ex) * (ey * ey) * F32((boost_fx - 0.45) * 0.34)
                gcol = hex_rgb("#42e4ff") if (vname == "rainbow_road" or self._boost_t > 0.0 or self._overtake_t > 0.0) else hex_rgb("#ff9836")
                fb.rgb[:, :edge_w] += gcol * glow_m[..., None]
                fb.rgb[:, W - edge_w :] += gcol * glow_m[:, ::-1, None]

        # True First-Person Player Kart Nose, Rotating Steering Wheel & Gloved Hands
        _, _, y0, gx, gy = self._ensure_cockpit_grid(H, W)
        sub_rgb = fb.rgb[y0:H, :]
        sub_z = fb.zbuf[y0:H, :]
        sub_mat = fb.matbuf[y0:H, :]

        active_surge = (self._boost_t > 0.0) or (self._overtake_t > 0.0)
        vib_x = math.sin(self.t * 44.0) * (0.30 if active_surge else 0.10)
        vib_y = (0.55 * self._kick_jolt + 0.28 * math.sin(self.t * 36.0) * (1.0 if active_surge else 0.22)) * (H / 88.0)

        scale = min(H / 88.0, W / 112.0)
        cx = W * 0.5 + vib_x + self._steer_angle * (2.8 * scale)
        cy = H * 0.885 + vib_y
        R_wheel = max(4.0, 16.2 * scale)
        R_tube = max(1.0, 2.35 * scale)
        px_aa = 0.85

        rim_col = theme["rim_base"]
        if active_surge or is_drop:
            rim_col = hex_rgb("#6cf4ff") * F32(0.65) + hex_rgb("#ffe066") * F32(0.35)
        rim_gain = F32(0.22 + 0.32 * energy + (0.35 if active_surge else 0.0) + 0.18 * kick_env)

        def paint(mask_a: np.ndarray, col, mat_id: int):
            m = mask_a > F32(0.02)
            if not m.any():
                return
            a = mask_a[..., None]
            sub_rgb[:] = sub_rgb * (F32(1.0) - a) + col * a
            solid = mask_a > F32(0.45)
            sub_z[solid] = F32(0.05)
            sub_mat[solid] = U8(mat_id)

        # Front Kart Wheel Fenders
        steer_shift = self._steer_angle * (3.6 * scale)
        fender_col = hex_rgb("#191c26")
        fender_hi = hex_rgb("#394054")
        for side in (-1.0, 1.0):
            fx = cx + side * (34.0 * scale) + steer_shift * 0.6
            fy = cy + 6.0 * scale
            d_fend = _sd_box(gx, gy, fx, fy, 6.8 * scale, 9.8 * scale, 3.0 * scale)
            fa = _aa(d_fend, px_aa)
            if (fa > F32(0.02)).any():
                f_sh = np.clip((fy - gy + 5.5 * scale) / F32(13.0 * scale), F32(0.0), F32(1.0))[..., None]
                fc = fender_col * (F32(1.0) - f_sh * F32(0.45)) + fender_hi * (f_sh * F32(0.45)) + rim_col * (f_sh * rim_gain * F32(0.20))
                paint(fa, fc, MAT_CHAR)

        # Classic MK64 Cherry-Red Painted Kart Cowling & White/Gold Racing Stripe
        dx_c = gx - F32(cx)
        dy_c = gy - F32(cy)
        taper = np.where(dy_c < F32(0.0), F32(1.0) + F32(0.028 / max(scale, 0.2)) * (-dy_c), F32(1.0))
        d_hood = _sd_box(dx_c * taper, dy_c, 0.0, 7.0 * scale, 27.5 * scale, 16.2 * scale, 8.2 * scale)
        hood_a = _aa(d_hood, px_aa)
        if (hood_a > F32(0.02)).any():
            top_g = np.clip((F32(9.0 * scale) - dy_c) / F32(20.0 * scale), F32(0.0), F32(1.0))
            edge_rim = np.exp(-np.square(np.maximum(d_hood + F32(1.4 * scale), F32(0.0)) / F32(max(2.0 * scale, 0.8))))
            red_lo = hex_rgb("#82141f")
            red_hi = hex_rgb("#de2834")
            hood_col = red_lo * (F32(1.0) - top_g[..., None]) + red_hi * top_g[..., None]

            in_stripe = np.abs(dx_c) < F32(4.0 * scale)
            in_pin = (np.abs(dx_c) >= F32(4.0 * scale)) & (np.abs(dx_c) < F32(5.1 * scale))
            white_c = hex_rgb("#eef2f8") * (F32(0.75) + F32(0.25) * top_g[..., None])
            gold_c = hex_rgb("#f5c838")
            hood_col = np.where(in_stripe[..., None], white_c, np.where(in_pin[..., None], gold_c, hood_col))
            hood_col = hood_col + rim_col * (edge_rim * top_g * rim_gain * F32(0.45))[..., None]
            paint(hood_a, hood_col, MAT_METAL)

            d_dash = _sd_box(dx_c, dy_c, 0.0, -7.2 * scale, 10.0 * scale, 2.5 * scale, 1.2 * scale)
            paint(_aa(d_dash, px_aa) * hood_a, hex_rgb("#121520"), MAT_CHAR)
            for li, lx_off in enumerate((-4.6, 0.0, 4.6)):
                dl = np.hypot(dx_c - F32(lx_off * scale), dy_c + F32(7.2 * scale)) - F32(1.05 * scale)
                lit = active_surge or is_drop or (li == 0 and energy > 0.25) or (li == 1 and energy > 0.50) or (li == 2 and kick_env > 0.45)
                lcol = (hex_rgb("#4ef0ff") if li == 0 else (hex_rgb("#ffd840") if li == 1 else hex_rgb("#ff4e82"))) * F32(1.05 if lit else 0.22)
                paint(_aa(dl, px_aa), lcol, MAT_GLOW if lit else MAT_CHAR)

        # Rotating Steering Wheel
        ca = F32(math.cos(self._steer_angle))
        sa = F32(math.sin(self._steer_angle))
        wx = dx_c * ca + dy_c * sa
        wy = -dx_c * sa + dy_c * ca

        r_inner = R_wheel - R_tube * 0.45
        d_sp_l = _sd_capsule(wx, wy, 0.0, 0.0, -r_inner * 0.94, r_inner * 0.16, max(0.75, 1.65 * scale))
        d_sp_r = _sd_capsule(wx, wy, 0.0, 0.0, r_inner * 0.94, r_inner * 0.16, max(0.75, 1.65 * scale))
        d_sp_b = _sd_capsule(wx, wy, 0.0, 0.0, 0.0, r_inner * 0.95, max(0.75, 1.80 * scale))
        d_spokes = np.minimum(np.minimum(d_sp_l, d_sp_r), d_sp_b)
        sp_a = _aa(d_spokes, px_aa)
        if (sp_a > F32(0.02)).any():
            sp_sh = np.clip(F32(0.78) - wy / F32(max(R_wheel * 1.4, 1.0)), F32(0.35), F32(1.0))[..., None]
            paint(sp_a, hex_rgb("#b0bcd2") * sp_sh + rim_col * (rim_gain * F32(0.18)), MAT_METAL)

        r_dist = np.hypot(wx, wy)
        d_rim_outer = np.abs(r_dist - F32(R_wheel)) - F32(R_tube + 0.65 * scale)
        paint(_aa(d_rim_outer, px_aa) * F32(0.78), hex_rgb("#0d1018"), MAT_CHAR)

        d_rim = np.abs(r_dist - F32(R_wheel)) - F32(R_tube)
        rim_a = _aa(d_rim, px_aa)
        if (rim_a > F32(0.02)).any():
            tube_n = np.clip(F32(1.0) - np.abs(r_dist - F32(R_wheel)) / F32(max(R_tube, 0.5)), F32(0.0), F32(1.0))
            top_light = np.clip(F32(0.65) - dy_c / F32(max(R_wheel * 1.6, 1.0)), F32(0.20), F32(1.0))
            grip_base = hex_rgb("#1c2230") + hex_rgb("#3e4862") * (tube_n * top_light)[..., None]

            top_band = (wy < F32(-R_wheel * 0.55)) & (np.abs(wx) < F32(2.4 * scale))
            band_gold = (wy < F32(-R_wheel * 0.55)) & (np.abs(wx) < F32(1.0 * scale))
            wheel_col = np.where(
                band_gold[..., None],
                hex_rgb("#ffe048"),
                np.where(top_band[..., None], hex_rgb("#f02e40"), grip_base),
            )
            wheel_col = wheel_col + rim_col * (tube_n * top_light * rim_gain * F32(0.35))[..., None]
            paint(rim_a, wheel_col, MAT_CHAR)

        R_hub = max(2.0, 5.2 * scale)
        d_hub = r_dist - F32(R_hub)
        hub_a = _aa(d_hub, px_aa)
        if (hub_a > F32(0.02)).any():
            hub_ring = r_dist > F32(R_hub * 0.78)
            paint(hub_a, np.where(hub_ring[..., None], hex_rgb("#d8e2f0"), hex_rgb("#d42434")), MAT_METAL)
            paint(_aa(r_dist - F32(R_hub * 0.44), px_aa), hex_rgb("#ffe258") * F32(0.95 + 0.25 * kick_env), MAT_GLOW)

        # Racing-Gloved Hands gripping at 9:30 & 2:30
        glove_w = hex_rgb("#f4f2ec")
        glove_sh = hex_rgb("#bfb8b0")
        cuff_red = hex_rgb("#dc2638")
        sleeve_dark = hex_rgb("#202638")

        for side in (-1.0, 1.0):
            ang_grip = side * 1.32
            lx_h = math.sin(ang_grip) * R_wheel
            ly_h = -math.cos(ang_grip) * R_wheel
            hx = cx + lx_h * float(ca) - ly_h * float(sa)
            hy = cy + lx_h * float(sa) + ly_h * float(ca)
            wx_w = hx + side * (4.8 * scale)
            wy_w = hy + (4.6 * scale)
            ax_arm = hx + side * (15.5 * scale)
            ay_arm = H + 5.0 * scale

            paint(_aa(_sd_capsule(gx, gy, wx_w, wy_w, ax_arm, ay_arm, max(1.3, 3.3 * scale)), px_aa), sleeve_dark, MAT_CHAR)
            paint(_aa(_sd_capsule(gx, gy, hx + side * (2.4 * scale), hy + (2.2 * scale), wx_w, wy_w, max(1.2, 3.0 * scale)), px_aa), cuff_red, MAT_CHAR)

            d_palm = _sd_capsule(
                gx, gy,
                hx - side * (0.7 * scale), hy - (1.8 * scale),
                hx + side * (1.6 * scale), hy + (2.1 * scale),
                max(1.2, 2.95 * scale),
            )
            d_thumb = _sd_capsule(
                gx, gy,
                hx - side * (0.4 * scale), hy - (0.5 * scale),
                hx - side * (2.3 * scale), hy - (1.6 * scale),
                max(0.85, 1.60 * scale),
            )
            d_hand = np.minimum(d_palm, d_thumb)
            paint(_aa(d_hand - F32(0.65 * scale), px_aa) * F32(0.72), hex_rgb("#141824"), MAT_CHAR)
            ha = _aa(d_hand, px_aa)
            if (ha > F32(0.02)).any():
                h_sh = np.clip(F32(0.86) - (gy - F32(hy)) / F32(max(8.5 * scale, 1.0)), F32(0.35), F32(1.0))[..., None]
                h_col = glove_sh * (F32(1.0) - h_sh) + glove_w * h_sh + rim_col * (rim_gain * F32(0.14))
                paint(ha, h_col, MAT_CHAR)

    # ----------------------------------------------------------------------
    # Scene Render Entrypoints
    # ----------------------------------------------------------------------
    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W = px.shape[0], px.shape[1]
        if H < 2 or W < 1:
            return px
        fb = self._render_frame_3d(W, H, telem)
        px[:] = np.clip(fb.rgb, F32(0.0), F32(1.0))
        return px

    def render(self, cv, mode: str = "ascii", telem=None) -> None:
        if telem is None:
            from ..telemetry import Telemetry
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

    # ----------------------------------------------------------------------
    # Clean, Nostalgic Mario Kart 64 Minimal Corner HUD Overlay
    # ----------------------------------------------------------------------
    def draw_overlay(self, cv, telem=None) -> None:
        w, h = cv.w, cv.h
        if w < 64 or h < 16:
            return

        vname = self.variants[self.variant % len(self.variants)]
        theme = _TRACK_THEMES[vname]
        acc = theme["hud_accent"]
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False

        place_info = {
            1: ("1ST", (1.00, 0.88, 0.28)),
            2: ("2ND", (0.68, 0.92, 1.00)),
            3: ("3RD", (1.00, 0.64, 0.34)),
            4: ("4TH", (1.00, 0.44, 0.48)),
        }
        p_txt, p_col = place_info.get(self._place, ("3RD", (1.0, 0.64, 0.34)))

        lx, ly = 2, 2
        cv.shade(lx, ly, 21, 2, 0.32)
        cv.fill(lx, ly, 21, 2, " ")
        cv.text(lx + 1, ly, f"#{p_txt}", p_col)
        cv.text(lx + 7, ly, f"LAP {self._lap}/3", (0.96, 0.97, 1.0))

        kmh = int(min(264, self._player_speed * 5.2 + 20.0 * self._fov_warp))
        if self._boost_t > 0.0:
            cv.text(lx + 1, ly + 1, ">> TURBO BOOST! <<", (0.42, 0.98, 1.0))
        elif self._overtake_t > 0.0:
            cv.text(lx + 1, ly + 1, ">>  OVERTAKE!!  <<", (1.0, 0.88, 0.34))
        elif self._draft_target_name is not None and self._draft_charge > 0.2:
            cv.text(lx + 1, ly + 1, ">> SLIPSTREAM!  <<", (0.62, 0.96, 1.0))
        elif is_drop:
            cv.text(lx + 1, ly + 1, ">> MINI-TURBO!  <<", (1.0, 0.86, 0.32))
        else:
            cv.text(lx + 1, ly + 1, f"150cc · {kmh:3d} KM/H", acc)

        rx = w - 21
        if rx > lx + 23:
            cv.shade(rx, ly, 19, 2, 0.32)
            cv.fill(rx, ly, 19, 2, " ")
            items = (
                ("[*] STARMAN", (1.00, 0.90, 0.34)),
                ("[>] MUSHROOM", (0.45, 0.96, 1.00)),
                ("[o] GRN SHELL", (0.38, 0.94, 0.56)),
                ("[+] GOLD TURBO", (1.00, 0.58, 0.90)),
            )
            it_txt, it_col = items[self._item_idx % len(items)]
            if self._item_flash > 0.25:
                it_txt, it_col = ("[?] ITEM BOX!", (1.0, 0.98, 0.55))
            cv.text(rx + 1, ly, it_txt, it_col)
            track_short = {"rainbow_road": "RAINBOW RD", "koopa_coast": "KOOPA CST", "royal_raceway": "ROYAL CIR"}[vname]
            cv.text(rx + 1, ly + 1, f"GP · {track_short}", (0.86, 0.90, 0.96))
