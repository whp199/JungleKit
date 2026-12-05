# SPDX-License-Identifier: AGPL-3.0-or-later
"""Not Quite My Tempo — 3D Whiplash comedy rehearsal studio scene.

Gemma-chan procedurally stalks, points, counts, claps, shoves a giant ticking
metronome, and dramatically hoists a folding chair while stick-body Claude sits
behind a full 3D acoustic drum kit sweating bullets and trying his absolute best
to survive 170+ BPM breakcore / jungle drum edits under a golden chiaroscuro
spotlight!
"""

from __future__ import annotations

import math
import numpy as np

from ..telemetry import Telemetry
from ..util import Drift, clamp, lerp_angle
from ._characters import CLAUDE, GEMMA, draw_claude_3d, draw_gemma_3d
from ._gfx3d import (
    F32,
    I32,
    MAT_CHAR,
    MAT_GLOW,
    MAT_METAL,
    MAT_TERRAIN,
    U8,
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
from .base import Scene
from .whiplash_props import (
    CHAIR_REST_POS,
    CHAIR_REST_YAW,
    KIT_ORIGIN,
    KIT_YAW,
    LOOKS,
    SPOT_ORIGIN,
    SPOT_TARGET,
    STAND_POS,
    STOOL_POS,
    DrumKit3D,
    StudioProps3D,
    render_studio_room,
    rot_euler,
    rot_y,
)

# -----------------------------------------------------------------------------
# Music-synced Whiplash comedy captions (strictly clean ASCII/Latin, zero tofu)
# -----------------------------------------------------------------------------
_CAPTIONS = {
    "point_count": (
        "NOT QUITE MY TEMPO, NYO~",
        "WERE YOU RUSHING OR WERE YOU DRAGGING?!",
        "COUNT WITH ME: ONE · TWO · THREE · FOUR!",
        "{bpm} BPM — FASTER, CLAUDE!",
    ),
    "lean_glare": (
        "THAT GHOST NOTE DRAGGED, NYO~",
        "WERE YOU RUSHING OR DRAGGING?!",
        "AGAIN! FROM BAR ONE!",
        "SHARPER ON THE SNARE! MORE SWEAT!",
    ),
    "pace_stalk": (
        "AGAIN! FROM BAR ONE!",
        "NOT QUITE MY TEMPO, NYO~",
        "LISTEN TO THE BREAKS, CLAUDE!",
        "DON'T DROP THE DOWNBEAT, NYO~",
    ),
    "beat_clap": (
        "ON THE TWO AND FOUR! CLAP! CLAP!",
        "{bpm} BPM — FASTER, CLAUDE!",
        "FASTER! ARE YOU EVEN TRYING?!",
        "DOUBLE-TIME THAT AMEN BREAK!",
    ),
    "metronome_shove": (
        "MY METRONOME IS CRYING RIGHT NOW.",
        "SEE THIS PENDULUM? STAY ON IT, NYO~",
        "{bpm} BPM — NOT {bpm_off} BPM!",
        "TICK · TOCK · YOU'RE DRAGGING!",
    ),
    "chair_hoist": (
        "DON'T MAKE ME RAISE THE FOLDING CHAIR~",
        "ONE MORE DRAGGED SNARE AND THE CHAIR FLIES!",
        "PLAY LIKE YOUR CONTEXT WINDOW DEPENDS ON IT!",
    ),
    "impressed_nod": (
        "WAIT... OKAY, NOT BAD, DUMMY~",
        "HMM... ALMOST MY TEMPO, NYO~",
        "OH! THAT FILL ACTUALLY SLAPPED!",
    ),
    "drummer_overdrive": (
        "CLAUDE: *FRANTIC {bpm} BPM STICK NOISES*",
        "CLAUDE: *SWEATING IN 16TH-NOTE CHOPS*",
    ),
}

_GEMMA_STATES = (
    "point_count",
    "lean_glare",
    "pace_stalk",
    "beat_clap",
    "metronome_shove",
    "chair_hoist",
    "impressed_nod",
)

_CAM_SHOTS = ("twoshot", "drummer", "conductor", "wide")


def _safe_float(val, default: float = 0.0, lo: float = -1e6, hi: float = 1e6) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return lo if x < lo else (hi if x > hi else x)


class WhiplashScene(Scene):
    """Hilarious 3D Whiplash studio: Gemma-chan teasing Claude on the acoustic drums!"""

    key = "whiplash"
    title = "Not Quite My Tempo"
    subtitle = "Gemma-chan teasing Claude on the drums"
    default_genre = "breakcore"
    kind = "pixels"
    variants = ("conservatory", "carnegie_stage", "midnight_practice")
    variant_labels = ("Shaffer Studio · Gold", "Carnegie Spotlight", "3 AM Shed · Neon")

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        if self.rng is None:
            self.rng = np.random.default_rng(174)
        rng = self.rng

        self._fb: FrameBuffer3D | None = None
        self._cam = Camera3D(pos=(0.18, 1.48, 3.65), target=(0.04, 1.00, -0.25), fov_deg=45.0, W=140, H=88)
        self._held = None

        # Precomputed 3D studio drum kit & Whiplash props
        self._kit = DrumKit3D()
        self._props = StudioProps3D()

        # Smooth non-repeating organic drift signals for camera & subtle motion
        self._drift_cx = Drift(period=7.5, seed=int(rng.integers(1 << 30)))
        self._drift_cy = Drift(period=9.2, seed=int(rng.integers(1 << 30)))
        self._drift_cz = Drift(period=11.0, seed=int(rng.integers(1 << 30)))
        self._drift_spot = Drift(period=5.8, seed=int(rng.integers(1 << 30)))

        # Audio telemetry state & smoothed envelopes
        self._kick_s = 0.0
        self._snare_s = 0.0
        self._hat_s = 0.0
        self._energy_s = 0.45
        self._chaos_s = 0.25
        self._last_kick_hits = 0
        self._last_snare_hits = 0
        self._last_slice = -1
        self._last_bar = -1
        self._last_beat = -1
        self._last_section = ""
        self._last_track = -1
        self._was_drop = False
        self._prev_snare = 0.0
        self._prev_kick = 0.0

        # Claude drumming hand state (viewer-left L, viewer-right R in kit coords)
        # Note: Claude faces +Z, so kit -X is Claude's RIGHT hand (hi-hat/snare), +X is LEFT (snare/toms/ride)
        self._hand_l_target = "snare"      # viewer-left (-X) hand target
        self._hand_r_target = "tom_mid"    # viewer-right (+X) hand target
        self._hand_l_strike = 0.6          # 0=impact on head, 1=raised windup
        self._hand_r_strike = 0.8
        self._hand_l_prev_tip = self._kit.hit_targets["snare"].copy()
        self._hand_r_prev_tip = self._kit.hit_targets["tom_mid"].copy()
        self._sweat_level = 0.38
        self._claude_flinch = 0.0
        self._overdrive = 0.0

        # Procedural Gemma-chan comedy state machine (starts in iconic ref #2 pointing pose!)
        self._g_state = "point_count"
        self._g_state_t = 0.0
        self._g_state_bars_left = 4
        self._g_pos = np.array([1.02, 0.0, 0.14], F32)
        self._g_tgt = np.array([1.02, 0.0, 0.14], F32)
        self._g_yaw = -0.44
        self._g_tgt_yaw = -0.44
        self._g_pitch = 0.04
        self._g_tgt_pitch = 0.04
        self._g_pace_wp_idx = 0
        self._g_pace_timer = 0.0
        self._g_walk_phase = 0.0
        self._g_clap_flash = 0.0

        # Procedural 3D multi-camera director (starts on iconic Two-Shot Hero!)
        self._cam_shot = "twoshot"
        self._cam_shot_t = 0.0
        self._cam_bars_left = 4
        self._cam_side = 1.0
        self._cam_push = 0.0
        self._cam_shake = 0.0
        self._cam_cut_pending = False

        # Music-synced caption state (cleanly updated only on musical/state events)
        self._caption_text = "NOT QUITE MY TEMPO, NYO~"
        self._caption_age = 0.0
        self._caption_hold = 4.2

        # Floating golden studio dust motes inside the spotlight cone (56 motes)
        n_dust = 56
        ang = rng.uniform(0.0, 2.0 * math.pi, n_dust)
        rad = np.sqrt(rng.uniform(0.02, 1.0, n_dust)) * 2.15
        self._dust_base = np.stack(
            [
                SPOT_TARGET[0] + np.cos(ang) * rad,
                rng.uniform(0.28, 3.85, n_dust),
                SPOT_TARGET[2] + np.sin(ang) * rad,
            ],
            axis=1,
        ).astype(F32)
        self._dust_amp = rng.uniform(0.08, 0.30, (n_dust, 3)).astype(F32)
        self._dust_freq = rng.uniform(0.25, 0.85, (n_dust, 3)).astype(F32)
        self._dust_ph = rng.uniform(0.0, 6.28, (n_dust, 3)).astype(F32)
        self._dust_r = rng.uniform(0.018, 0.042, n_dust).astype(F32)

        # Ballistic flying anime sweat droplets from Claude's starburst head (max 14)
        self._sweat_pos = np.zeros((14, 3), F32)
        self._sweat_vel = np.zeros((14, 3), F32)
        self._sweat_life = np.zeros(14, F32)
        self._sweat_max = np.ones(14, F32)
        self._sweat_cursor = 0
        self._sweat_cd = 0.0

        # Golden drum-hit & clap sparks (max 28)
        self._spk_pos = np.zeros((28, 3), F32)
        self._spk_vel = np.zeros((28, 3), F32)
        self._spk_life = np.zeros(28, F32)
        self._spk_col = np.zeros((28, 3), F32)
        self._spk_cursor = 0

        # Loose tumbling 3D ivory sheet-music pages blown off the stand on wild drops! (max 6)
        self._pg_pos = np.zeros((6, 3), F32)
        self._pg_vel = np.zeros((6, 3), F32)
        self._pg_rot = np.zeros((6, 3), F32)
        self._pg_spin = np.zeros((6, 3), F32)
        self._pg_life = np.zeros(6, F32)
        self._pg_cursor = 0
        self._page_quad_v = np.array(
            [[-0.09, -0.12, 0.0], [0.09, -0.12, 0.0], [0.09, 0.12, 0.0], [-0.09, 0.12, 0.0]],
            F32,
        )
        self._page_quad_t = np.array([[0, 1, 2], [0, 2, 3]], I32)
        self._page_quad_c = np.array([hex_rgb("#f5eedc"), hex_rgb("#ece3cd")], F32)

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self):
        self._held = None

    def on_variant(self):
        self._held = None

    def resize(self, w, h):
        self._held = None

    def on_exit(self):
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._held = None

    def _look_key(self) -> str:
        return self.variants[self.variant % len(self.variants)]

    # -- particle spawners -------------------------------------------------
    def _spawn_sweat(self, head_pos: np.ndarray, intensity: float = 1.0) -> None:
        i = self._sweat_cursor % len(self._sweat_life)
        self._sweat_cursor += 1
        side = -1.0 if (i % 2 == 0) else 1.0
        ang = float(self.rng.uniform(-0.35, 0.45))
        spd = float(self.rng.uniform(0.82, 1.38)) * (0.85 + 0.30 * intensity)
        self._sweat_pos[i] = head_pos + np.array([side * 0.22, float(self.rng.uniform(0.06, 0.20)), 0.08], F32)
        self._sweat_vel[i] = np.array(
            [
                side * math.cos(ang) * spd,
                float(self.rng.uniform(0.95, 1.65)) * (0.9 + 0.22 * intensity),
                math.sin(ang) * spd * 0.40 + 0.18,
            ],
            F32,
        )
        life = float(self.rng.uniform(0.38, 0.62))
        self._sweat_life[i] = F32(life)
        self._sweat_max[i] = F32(life)

    def _spawn_sparks(self, pos: np.ndarray, col: np.ndarray, count: int = 4, speed: float = 1.6) -> None:
        n = len(self._spk_life)
        for _ in range(count):
            i = self._spk_cursor % n
            self._spk_cursor += 1
            az = float(self.rng.uniform(0.0, 2.0 * math.pi))
            el = float(self.rng.uniform(0.25, 1.25))
            sp = float(self.rng.uniform(0.55, 1.15)) * speed
            self._spk_pos[i] = pos
            self._spk_vel[i] = np.array(
                [math.cos(az) * math.cos(el) * sp, math.sin(el) * sp, math.sin(az) * math.cos(el) * sp],
                F32,
            )
            self._spk_life[i] = F32(self.rng.uniform(0.18, 0.36))
            self._spk_col[i] = col

    def _spawn_loose_page(self) -> None:
        i = self._pg_cursor % len(self._pg_life)
        self._pg_cursor += 1
        self._pg_pos[i] = STAND_POS + np.array([
            float(self.rng.uniform(-0.14, 0.14)),
            1.22,
            float(self.rng.uniform(-0.08, 0.08)),
        ], F32)
        self._pg_vel[i] = np.array([
            float(self.rng.uniform(0.35, 0.95)),
            float(self.rng.uniform(0.75, 1.35)),
            float(self.rng.uniform(-0.35, 0.45)),
        ], F32)
        self._pg_rot[i] = self.rng.uniform(0.0, 6.28, 3).astype(F32)
        self._pg_spin[i] = self.rng.uniform(-3.2, 3.2, 3).astype(F32)
        self._pg_life[i] = F32(self.rng.uniform(2.8, 4.4))

    # -- procedural comedy & camera directors ------------------------------
    def _pick_caption(self, key: str, bpm: float) -> None:
        pool = _CAPTIONS.get(key) or _CAPTIONS["point_count"]
        raw = pool[int(self.rng.integers(0, len(pool)))]
        b_int = int(round(clamp(bpm, 80.0, 240.0)))
        b_off = b_int - 2 if self.rng.random() < 0.5 else b_int + 3
        self._caption_text = raw.format(bpm=b_int, bpm_off=b_off)
        self._caption_age = 0.0
        self._caption_hold = float(self.rng.uniform(3.4, 5.6))

    def _set_gemma_state(self, new_state: str, bpm: float) -> None:
        self._g_state = new_state
        self._g_state_t = 0.0
        self._g_state_bars_left = int(self.rng.integers(2, 6)) if new_state != "impressed_nod" else int(self.rng.integers(2, 3))
        if new_state == "point_count":
            self._g_tgt = np.array([
                float(self.rng.uniform(0.88, 1.24)),
                0.0,
                float(self.rng.uniform(-0.06, 0.34)),
            ], F32)
            self._g_tgt_yaw = float(self.rng.uniform(-0.56, -0.30))
            self._g_tgt_pitch = 0.05
        elif new_state == "lean_glare":
            self._g_tgt = np.array([
                float(self.rng.uniform(0.62, 0.80)),
                0.0,
                float(self.rng.uniform(-0.24, -0.02)),
            ], F32)
            self._g_tgt_yaw = -0.88
            self._g_tgt_pitch = 0.18
        elif new_state == "pace_stalk":
            self._g_pace_timer = 0.0
            self._pick_pace_waypoint()
        elif new_state == "beat_clap":
            self._g_tgt = np.array([
                float(self.rng.uniform(0.74, 0.96)),
                0.0,
                float(self.rng.uniform(-0.30, -0.06)),
            ], F32)
            self._g_tgt_yaw = -0.74
            self._g_tgt_pitch = 0.08
        elif new_state == "metronome_shove":
            self._g_tgt = np.array([
                float(self.rng.uniform(0.76, 0.96)),
                0.0,
                float(self.rng.uniform(-0.04, 0.22)),
            ], F32)
            self._g_tgt_yaw = -0.52
            self._g_tgt_pitch = 0.06
        elif new_state == "chair_hoist":
            self._g_tgt = np.array([
                float(self.rng.uniform(1.04, 1.36)),
                0.0,
                float(self.rng.uniform(-0.08, 0.26)),
            ], F32)
            self._g_tgt_yaw = -0.44
            self._g_tgt_pitch = -0.04
        elif new_state == "impressed_nod":
            self._g_tgt = np.array([
                float(self.rng.uniform(0.95, 1.28)),
                0.0,
                float(self.rng.uniform(0.04, 0.36)),
            ], F32)
            self._g_tgt_yaw = -0.38
            self._g_tgt_pitch = 0.02

        self._pick_caption(new_state, bpm)

    def _pick_pace_waypoint(self) -> None:
        # Procedural non-repeating studio pacing spots around Claude's drum kit!
        waypoints = (
            (1.68, 0.18, -0.72),    # wide stage-right prowl
            (0.92, 0.56, -0.58),    # front-right inspection
            (0.28, 0.88, -0.95),    # dead front of kick drum
            (-1.26, 0.64, 0.58),    # checking sheet music stand on stage left!
            (1.38, -0.48, -1.15),   # creeping behind ride cymbal
        )
        choices = [i for i in range(len(waypoints)) if i != self._g_pace_wp_idx]
        idx = choices[int(self.rng.integers(0, len(choices)))]
        self._g_pace_wp_idx = idx
        wx, wz, wyaw = waypoints[idx]
        self._g_tgt = np.array([
            wx + float(self.rng.uniform(-0.14, 0.14)),
            0.0,
            wz + float(self.rng.uniform(-0.14, 0.14)),
        ], F32)
        self._g_tgt_yaw = wyaw + float(self.rng.uniform(-0.14, 0.14))
        self._g_tgt_pitch = 0.04
        self._g_pace_timer = float(self.rng.uniform(1.8, 3.0))

    def _transition_gemma(self, telem: Telemetry, bpm: float) -> None:
        sec = str(getattr(telem, "section", "") or "").lower()
        is_drop = bool(getattr(telem, "is_drop", False))
        is_bd = bool(getattr(telem, "is_breakdown", False))
        energy = _safe_float(getattr(telem, "energy", 0.5), 0.5, 0.0, 1.0)
        chaos = _safe_float(getattr(telem, "chaos", 0.3), 0.3, 0.0, 1.0)

        weights: dict[str, float] = {
            "point_count": 1.4,
            "lean_glare": 1.2,
            "pace_stalk": 1.0,
            "beat_clap": 1.2,
            "metronome_shove": 1.1,
            "chair_hoist": 0.65,
            "impressed_nod": 0.25,
        }
        if "build" in sec:
            weights["chair_hoist"] = 2.0
            weights["beat_clap"] = 2.2
            weights["metronome_shove"] = 1.6
            weights["impressed_nod"] = 0.0
        elif is_bd:
            weights["metronome_shove"] = 2.4
            weights["pace_stalk"] = 2.1
            weights["lean_glare"] = 2.0
            weights["chair_hoist"] = 0.9
            weights["impressed_nod"] = 0.0
        elif is_drop:
            weights["beat_clap"] = 2.2
            weights["point_count"] = 2.2
            weights["lean_glare"] = 1.8
            weights["pace_stalk"] = 1.3
            if energy > 0.72:
                weights["impressed_nod"] = 1.05
            if chaos > 0.68:
                weights["chair_hoist"] = 1.15

        # Never pick exact same state twice in a row
        weights[self._g_state] = 0.0
        keys = list(weights.keys())
        probs = np.array([weights[k] for k in keys], dtype=np.float64)
        s = probs.sum()
        if s <= 1e-6:
            nxt = "point_count"
        else:
            probs /= s
            nxt = keys[int(self.rng.choice(len(keys), p=probs))]
        self._set_gemma_state(nxt, bpm)

    def _transition_camera(self, telem: Telemetry, bpm: float) -> None:
        chaos = _safe_float(getattr(telem, "chaos", 0.3), 0.3, 0.0, 1.0)
        is_drop = bool(getattr(telem, "is_drop", False))
        is_bd = bool(getattr(telem, "is_breakdown", False))

        weights = {
            "twoshot": 1.5,
            "drummer": 1.25,
            "conductor": 1.25,
            "wide": 1.15,
        }
        if is_drop and chaos > 0.45:
            weights["drummer"] = 2.4
            weights["twoshot"] = 1.6
        if self._g_state in ("point_count", "chair_hoist", "metronome_shove"):
            weights["conductor"] = 2.3
        if self._g_state == "pace_stalk" or is_bd:
            weights["wide"] = 2.2
        weights[self._cam_shot] = 0.0

        keys = list(weights.keys())
        probs = np.array([weights[k] for k in keys], dtype=np.float64)
        probs /= probs.sum()
        nxt = keys[int(self.rng.choice(len(keys), p=probs))]

        self._cam_shot = nxt
        self._cam_shot_t = 0.0
        self._cam_bars_left = int(self.rng.integers(3, 6))
        self._cam_side = -1.0 if self.rng.random() < 0.45 else 1.0
        self._cam_push = float(self.rng.uniform(0.18, 0.55))
        self._cam_cut_pending = True

        if nxt == "drummer" and (chaos > 0.50 or bpm > 168.0) and self._caption_age > 2.2:
            self._pick_caption("drummer_overdrive", bpm)

    # -- main simulation step ----------------------------------------------
    def update(self, dt: float, telem: Telemetry | None = None):
        dt = _safe_float(dt, 1.0 / 30.0, 0.0, 0.10)
        super().update(dt, telem)
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)

        # Advance smooth non-repeating drift fields
        self._drift_cx.step(dt)
        self._drift_cy.step(dt)
        self._drift_cz.step(dt)
        self._drift_spot.step(dt)

        # Sanitize telemetry inputs
        bpm = _safe_float(getattr(telem, "bpm", 170.0), 170.0, 60.0, 260.0)
        kick = _safe_float(getattr(telem, "kick_env", 0.0), 0.0, 0.0, 1.5)
        snare = _safe_float(getattr(telem, "snare_env", 0.0), 0.0, 0.0, 1.5)
        hat = _safe_float(getattr(telem, "hat_env", 0.0), 0.0, 0.0, 1.5)
        energy = _safe_float(getattr(telem, "energy", 0.45), 0.45, 0.0, 1.5)
        chaos = _safe_float(getattr(telem, "chaos", 0.25), 0.25, 0.0, 1.5)
        fx = _safe_float(getattr(telem, "fx_env", 0.0), 0.0, 0.0, 1.5)
        is_drop = bool(getattr(telem, "is_drop", False))
        is_bd = bool(getattr(telem, "is_breakdown", False))
        bar_idx = int(getattr(telem, "bar_index", 0) or 0)
        beat_idx = int(getattr(telem, "beat_index", 0) or 0)
        kick_hits = int(getattr(telem, "kick_hits", 0) or 0)
        snare_hits = int(getattr(telem, "snare_hits", 0) or 0)
        slice_idx = int(getattr(telem, "break_slice_idx", 0) or 0)
        section = str(getattr(telem, "section", "") or "")
        track_idx = int(getattr(telem, "track_index", 0) or 0)

        # Smooth envelopes for fluid physical reactions
        a_fast = 1.0 - math.exp(-dt * 24.0)
        a_med = 1.0 - math.exp(-dt * 9.0)
        self._kick_s = max(kick, self._kick_s * math.exp(-dt * 14.0))
        self._snare_s = max(snare, self._snare_s * math.exp(-dt * 15.0))
        self._hat_s += (hat - self._hat_s) * a_fast
        self._energy_s += (clamp(energy, 0.0, 1.0) - self._energy_s) * a_med
        self._chaos_s += (clamp(chaos, 0.0, 1.0) - self._chaos_s) * a_med

        overdrive_tgt = 1.0 if (chaos > 0.50 or bpm > 170.0 or "build" in section.lower()) and not is_bd else 0.0
        self._overdrive += (overdrive_tgt - self._overdrive) * (1.0 - math.exp(-dt * 5.0))

        # --- 1. Live Audio-Driven Drum Strikes! ---
        look = LOOKS[self._look_key()]
        snare_trig = (snare_hits > self._last_snare_hits) or (snare > 0.56 and self._prev_snare <= 0.56)
        kick_trig = (kick_hits > self._last_kick_hits) or (kick > 0.62 and self._prev_kick <= 0.62)
        drop_edge = is_drop and not self._was_drop
        bar_changed = (bar_idx != self._last_bar) and (self._last_bar >= 0)
        beat_changed = (beat_idx != self._last_beat) and (self._last_beat >= 0)
        section_changed = (section != self._last_section) and (self._last_section != "")
        track_changed = (track_idx != self._last_track) and (self._last_track >= 0)

        # Snare hits: snap left/right stick sharply onto chrome snare!
        if snare_trig:
            self._kit.strike("snare", 0.7 + 0.5 * snare)
            if (snare_hits % 2 == 0) or (self._hand_l_strike > 0.35):
                self._hand_l_target = "snare"
                self._hand_l_strike = 0.0
            else:
                self._hand_r_target = "snare"
                self._hand_r_strike = 0.0
            self._spawn_sparks(self._kit.hit_targets["snare"], np.array([1.0, 0.90, 0.56], F32), count=4, speed=1.45)
            self._cam_shake = max(self._cam_shake, 0.35 * snare)

        # Kick hits: subtle stage shake
        if kick_trig:
            self._cam_shake = max(self._cam_shake, 0.42 * kick)

        # Break slice jumps -> tumbling tom fills (high tom, mid tom, floor tom!)
        if slice_idx != self._last_slice and not is_bd:
            if chaos > 0.42 or "build" in section.lower() or (slice_idx % 4 == 3):
                toms = ("tom_hi", "tom_mid", "tom_floor")
                t_piece = toms[(slice_idx + bar_idx) % 3]
                self._kit.strike(t_piece, 0.55 + 0.5 * chaos)
                if t_piece == "tom_hi":
                    self._hand_l_target = "tom_hi"
                    self._hand_l_strike = 0.05
                else:
                    self._hand_r_target = t_piece
                    self._hand_r_strike = 0.05
            elif hat > 0.32:
                cym = "ride" if (is_drop and (bar_idx % 2 == 1)) else "hihat"
                self._kit.strike(cym, 0.45 + 0.45 * hat)
                if cym == "hihat":
                    self._hand_l_target = "hihat"
                    self._hand_l_strike = 0.08
                else:
                    self._hand_r_target = "ride"
                    self._hand_r_strike = 0.08

        # Crash cymbal explosions on drop onset, phrase accents, or big FX hits!
        if drop_edge or (bar_changed and is_drop and (bar_idx % 4 == 0)) or (fx > 0.58 and self.rng.random() < dt * 3.0):
            self._kit.strike("crash", 1.25)
            self._kit.strike("ride", 0.95)
            self._hand_l_target = "crash"
            self._hand_l_strike = 0.0
            self._hand_r_target = "ride"
            self._hand_r_strike = 0.05
            self._spawn_sparks(self._kit.hit_targets["crash"], look["cymbal_hi"], count=7, speed=2.2)
            self._spawn_sparks(self._kit.hit_targets["ride"], look["cymbal_hi"], count=5, speed=1.9)
            # Send loose ivory sheet-music pages fluttering off the stand!
            for _ in range(2 if drop_edge else 1):
                self._spawn_loose_page()
            self._cam_shake = max(self._cam_shake, 0.72)

        # Continuous frantic bounce back up after hits (scales faster at high BPM/chaos!)
        bpm_spd = (bpm / 160.0) * (1.0 + 0.65 * self._overdrive)
        self._hand_l_strike = min(1.0, self._hand_l_strike + dt * 7.8 * bpm_spd)
        self._hand_r_strike = min(1.0, self._hand_r_strike + dt * 8.2 * bpm_spd)
        # Keep Claude actively tapping hi-hat/snare on beat during active drums
        if not is_bd and self._hand_l_strike >= 0.98 and (hat > 0.25 or energy > 0.35):
            self._hand_l_target = "hihat" if (beat_idx % 2 == 0) else "snare"
            self._hand_l_strike = 0.12
            self._kit.strike(self._hand_l_target, 0.42)
        if not is_bd and self._hand_r_strike >= 0.98 and (energy > 0.38):
            self._hand_r_target = "ride" if is_drop else "tom_mid"
            self._hand_r_strike = 0.14
            self._kit.strike(self._hand_r_target, 0.38)

        # --- 2. Drum Kit Damped Spring Wobble ---
        self._kit.step(dt)

        # --- 3. Musical State Transitions for Gemma-chan & Multi-Cam Director ---
        self._g_state_t += dt
        self._cam_shot_t += dt
        self._caption_age += dt

        if bar_changed:
            self._g_state_bars_left -= 1
            self._cam_bars_left -= 1
            if self._g_state_bars_left <= 0 or section_changed or track_changed or drop_edge:
                if self.t > 5.0:  # Keep iconic opening two-shot + pointing intact for first 5s!
                    self._transition_gemma(telem, bpm)
            if self._cam_bars_left <= 0 or (drop_edge and self.t > 5.2) or (section_changed and self.t > 5.2):
                if self.t > 5.2:
                    self._transition_camera(telem, bpm)

        # Extra sheet-music page flutter on extreme breakcore chaos
        if chaos > 0.74 and not is_bd and self.rng.random() < dt * 0.55:
            self._spawn_loose_page()

        # Gemma pacing waypoints inside "pace_stalk"
        if self._g_state == "pace_stalk":
            self._g_pace_timer -= dt
            dist_wp = float(np.linalg.norm(self._g_tgt - self._g_pos))
            if self._g_pace_timer <= 0.0 or dist_wp < 0.08:
                self._pick_pace_waypoint()

        # Gemma beat-clap spark burst on beats 2 & 4 (beat_idx 1 and 3)!
        if beat_changed and self._g_state == "beat_clap" and (beat_idx % 2 == 1):
            self._g_clap_flash = 1.0
            self._claude_flinch = max(self._claude_flinch, 0.85)
            clap_w = self._g_pos + rot_y(self._g_yaw) @ np.array([0.0, 1.06, 0.34], F32)
            self._spawn_sparks(clap_w, np.array([1.0, 0.86, 0.42], F32), count=6, speed=1.4)
        self._g_clap_flash *= math.exp(-dt * 11.0)
        self._claude_flinch *= math.exp(-dt * 6.5)

        # Smooth spring locomotion for Gemma-chan across the studio floor
        prev_gx, prev_gz = float(self._g_pos[0]), float(self._g_pos[2])
        move_k = 1.0 - math.exp(-dt * (2.6 if self._g_state == "pace_stalk" else 3.8))
        self._g_pos = (self._g_pos + (self._g_tgt - self._g_pos) * F32(move_k)).astype(F32)
        self._g_yaw = lerp_angle(self._g_yaw, self._g_tgt_yaw, 1.0 - math.exp(-dt * 5.0))
        self._g_pitch += (self._g_tgt_pitch - self._g_pitch) * (1.0 - math.exp(-dt * 4.5))
        step_spd = math.hypot(float(self._g_pos[0]) - prev_gx, float(self._g_pos[2]) - prev_gz) / max(dt, 1e-4)
        self._g_walk_phase += dt * min(step_spd * 5.5, 11.0)

        # --- 4. Claude's Sweat Level & Flying 3D Sweat Droplets! ---
        tease_pressure = {
            "point_count": 0.22,
            "lean_glare": 0.42,
            "pace_stalk": 0.16,
            "beat_clap": 0.44,
            "metronome_shove": 0.48,
            "chair_hoist": 0.65,
            "impressed_nod": -0.25,
        }.get(self._g_state, 0.20)
        sweat_tgt = clamp(
            0.22 + 0.38 * self._energy_s + 0.45 * self._chaos_s + max(0.0, (bpm - 150.0) / 55.0) + tease_pressure,
            0.05,
            1.0,
        )
        self._sweat_level += (sweat_tgt - self._sweat_level) * (1.0 - math.exp(-dt * 3.5))

        claude_head_w = self._kit.throne_world + np.array([0.0, 1.32, 0.04], F32)
        self._sweat_cd -= dt
        if self._sweat_level > 0.28 and self._sweat_cd <= 0.0:
            self._spawn_sweat(claude_head_w, intensity=self._sweat_level)
            rate = 0.38 - 0.26 * self._sweat_level
            self._sweat_cd = max(0.08, rate * float(self.rng.uniform(0.75, 1.30)))

        # Step ballistic sweat droplets
        alive_sw = self._sweat_life > F32(0.0)
        if alive_sw.any():
            self._sweat_life[alive_sw] -= F32(dt)
            self._sweat_vel[alive_sw, 1] -= F32(6.2 * dt)
            self._sweat_pos[alive_sw] += self._sweat_vel[alive_sw] * F32(dt)

        # Step golden drum & clap sparks
        alive_sp = self._spk_life > F32(0.0)
        if alive_sp.any():
            self._spk_life[alive_sp] -= F32(dt)
            self._spk_vel[alive_sp, 1] -= F32(4.2 * dt)
            self._spk_pos[alive_sp] += self._spk_vel[alive_sp] * F32(dt)

        # Step fluttering loose sheet-music pages!
        alive_pg = self._pg_life > F32(0.0)
        if alive_pg.any():
            self._pg_life[alive_pg] -= F32(dt)
            # Gentle aerodynamic flutter & slow drift downward
            self._pg_vel[alive_pg, 1] += F32(-0.52 * dt)
            self._pg_vel[alive_pg, 1] = np.maximum(self._pg_vel[alive_pg, 1], F32(-0.42))
            self._pg_vel[alive_pg, 0] *= F32(math.exp(-dt * 0.45))
            self._pg_pos[alive_pg] += self._pg_vel[alive_pg] * F32(dt)
            self._pg_pos[alive_pg, 0] += np.sin(F32(self.t * 3.8) + self._pg_rot[alive_pg, 0]) * F32(0.32 * dt)
            self._pg_rot[alive_pg] += self._pg_spin[alive_pg] * F32(dt)
            hit_fl = alive_pg & (self._pg_pos[:, 1] < F32(0.04))
            self._pg_life[hit_fl] = F32(0.0)

        self._cam_shake *= math.exp(-dt * 12.0)

        # Record previous telemetry state for edge detection
        self._last_kick_hits = kick_hits
        self._last_snare_hits = snare_hits
        self._last_slice = slice_idx
        self._last_bar = bar_idx
        self._last_beat = beat_idx
        self._last_section = section
        self._last_track = track_idx
        self._was_drop = is_drop
        self._prev_snare = snare
        self._prev_kick = kick

    # -- procedural camera framing -----------------------------------------
    def _update_camera(self, W: int, H: int) -> Camera3D:
        dx = float(self._drift_cx.value())
        dy = float(self._drift_cy.value())
        dz = float(self._drift_cz.value())
        t = self.t

        # Tiny intense impact micro-shake on heavy snare/crash hits
        sh = self._cam_shake * (0.045 if self._cam_shot == "drummer" else 0.018)
        sh_x = sh * math.sin(t * 71.0)
        sh_y = sh * math.cos(t * 89.0)

        push = min(0.65, self._cam_shot_t * 0.065 * self._cam_push)
        gx, gz = float(self._g_pos[0]), float(self._g_pos[2])

        if self._cam_shot == "twoshot":
            # Classic Whiplash rehearsal two-shot: Claude + drums left-center, smug Gemma right-center!
            cam_pos = (
                0.24 + 0.20 * dx + sh_x,
                1.48 + 0.06 * dy + sh_y,
                3.74 - push * 0.45 + 0.12 * dz,
            )
            target = (0.08 + 0.10 * gx * 0.15, 0.98 + 0.03 * dy, -0.22)
            fov = 45.0
            roll = 0.0

        elif self._cam_shot == "drummer":
            # Intense over-the-cymbals drummer close-up onto Claude's sweating starburst face & sticks!
            # Always shoot from the open side away from Gemma so her sleeves never clip the near lens!
            side = -1.0 if gx >= -0.25 else 1.0
            cam_pos = (
                -0.46 + side * 0.88 + 0.12 * dx + sh_x,
                1.46 + 0.08 * dy + sh_y,
                1.46 - push * 0.30 + 0.08 * dz,
            )
            target = (-0.50, 1.06, -0.68)
            fov = 40.0
            roll = -0.020 * side + 0.014 * self._cam_shake * math.sin(t * 45.0)

        elif self._cam_shot == "conductor":
            # Dramatic low-angle upward shot of smug Gemma-chan pointing / hoisting chair / metronome!
            # Pull back & aim slightly higher when hoisting the folding chair so the full chair stays framed!
            hoisting = self._g_state == "chair_hoist"
            z_off = 2.78 if hoisting else 2.12
            tgt_y = 1.44 if hoisting else 1.15
            cam_pos = (
                clamp(gx - (0.86 if hoisting else 0.72) + 0.16 * dx, -1.7, 2.2) + sh_x,
                (0.96 if hoisting else 0.84) + 0.05 * dy + sh_y,
                clamp(gz + z_off - push * 0.34, 1.35, 3.65),
            )
            target = (gx - 0.18, tgt_y, gz - 0.08)
            fov = 48.0 if hoisting else 43.0
            roll = -0.018 + 0.008 * dx

        else:  # "wide"
            # Atmospheric wide chiaroscuro studio shot showing overhead lamp fixture, cone, rug, props & both!
            side = self._cam_side
            cam_pos = (
                1.35 * side + 0.28 * dx + sh_x,
                1.86 + 0.08 * dy + sh_y,
                4.92 - push * 0.40 + 0.16 * dz,
            )
            target = (-0.02, 1.24, -0.32)
            fov = 51.0
            roll = 0.0

        return self._cam.update(pos=cam_pos, target=target, fov_deg=fov, roll=roll, W=W, H=H)

    # -- Claude drumming + blurring wooden sticks --------------------------
    def _claude_arm_for(self, target_piece: str, strike: float, is_panic: bool):
        """Map live struck drum/cymbal target + strike phase to draw_claude_3d arm pose."""
        if is_panic and strike > 0.45:
            return "panic"
        if target_piece in ("crash", "ride", "hihat"):
            if strike < 0.34:
                return "drum_wide"
            return "drum_up"
        if target_piece in ("tom_hi", "tom_mid", "tom_floor"):
            # Reach forward/slightly out onto rack or floor tom
            p = 1.38 if strike < 0.34 else 2.02
            sp = 0.48 if target_piece == "tom_floor" else 0.24
            return (p, sp, 0.32 if strike < 0.34 else 0.58)
        # Snare drum: crisp high windup -> sharp downward whip!
        return "drum_hit" if strike < 0.34 else "drum_up"

    def _draw_drumming_claude(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        light_dir: np.ndarray,
        point_lights: list,
        beat_phase: float,
    ) -> None:
        """Render stick-body Claude seated on the drum throne, hammering the 3D kit!"""
        t = self.t
        R_kit = rot_y(KIT_YAW)
        throne_w = self._kit.throne_world

        # Hunch slightly forward toward the snare & shake fiercely on fills/flinches!
        jitter = 0.020 * self._overdrive * math.sin(t * 48.0) + 0.032 * self._claude_flinch * math.sin(t * 36.0)
        claude_pos = throne_w + R_kit @ np.array([jitter, 0.0, 0.0], F32)
        claude_pitch = 0.09 + 0.07 * self._overdrive + 0.05 * self._kick_s - 0.06 * self._claude_flinch
        claude_roll = 0.06 * math.sin(t * (14.0 if self._overdrive > 0.4 else 6.0)) + 0.07 * self._claude_flinch

        # Expressive desperation!
        is_panic = (self._g_state in ("chair_hoist", "metronome_shove")) or (self._chaos_s > 0.74)
        if self._g_state == "impressed_nod":
            expr = "happy"
        elif is_panic:
            expr = "panic"
        elif self._sweat_level > 0.46 or self._g_state in ("lean_glare", "beat_clap"):
            expr = "sweat"
        else:
            expr = "focused"

        arm_l = self._claude_arm_for(self._hand_l_target, self._hand_l_strike, is_panic)
        arm_r = self._claude_arm_for(self._hand_r_target, self._hand_r_strike, is_panic)

        draw_claude_3d(
            fb,
            cam,
            claude_pos,
            yaw=KIT_YAW + jitter * 1.4,
            pitch=claude_pitch,
            roll=claude_roll,
            scale=1.14,
            pulse=min(0.65, max(self._kick_s, self._snare_s * 0.75) * 0.65),
            energy=clamp(0.28 + 0.45 * self._energy_s + 0.22 * self._overdrive, 0.25, 0.92),
            light_dir=light_dir,
            point_lights=point_lights,
            t=t,
            expr=expr,
            stick_body=True,
            seated=True,
            arm_l=arm_l,
            arm_r=arm_r,
            drumsticks=True,
            sweat=clamp(self._sweat_level * 1.35, 0.0, 1.45),
        )

        # Extra golden overdrive motion-blur arcs sweeping over struck drumheads on >170 BPM / high chaos!
        if self._overdrive > 0.28:
            for tgt_key, prev_tip, side_s in (
                (self._hand_l_target, self._hand_l_prev_tip, -1.0),
                (self._hand_r_target, self._hand_r_prev_tip, 1.0),
            ):
                tgt = self._kit.hit_targets[tgt_key]
                hi_pt = tgt + R_kit @ np.array([side_s * 0.06, 0.24, -0.14], F32)
                draw_line_3d(
                    fb, cam, hi_pt, tgt,
                    np.array([1.0, 0.90, 0.62], F32),
                    width_px=1.35, mat_id=MAT_GLOW, additive=True,
                    alpha=0.34 * self._overdrive,
                )
            self._hand_l_prev_tip = self._kit.hit_targets[self._hand_l_target].copy()
            self._hand_r_prev_tip = self._kit.hit_targets[self._hand_r_target].copy()

    # -- Gemma-chan teasing & props ----------------------------------------
    def _draw_teasing_gemma_and_props(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        telem: Telemetry,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        point_lights: list,
    ) -> None:
        t = self.t
        beat_idx = int(getattr(telem, "beat_index", 0) or 0)
        beat_ph = _safe_float(getattr(telem, "beat_phase", 0.0), 0.0, 0.0, 1.0)
        st = self._g_state

        # Choose expressive face, arms, beat wagging & head bob per comedy state!
        head_bob = 0.025 * math.sin(beat_ph * 2.0 * math.pi)
        hair_sway = 0.08 * math.sin(t * 2.4) + 0.05 * math.sin(self._g_walk_phase)
        expr = "smug"
        arm_l = "hip"
        arm_r = "point"

        if st == "point_count":
            # Iconic Ref #2 smug pose: cheeky clenched fist + raised pointing finger wagging 1-2-3-4!
            expr = "tease" if (beat_idx % 4 == 0) else ("wink" if (beat_idx % 4 == 3) else "smug")
            arm_l = "fist"
            arm_r = "point"
            head_bob = -0.028 * math.exp(-beat_ph * 5.0)
        elif st == "lean_glare":
            expr = "smug"
            arm_l = "hip"
            arm_r = "hip"
            head_bob = -0.015 * math.sin(t * 4.0)
        elif st == "pace_stalk":
            expr = "smug"
            # Arms swinging briskly while prowling around the kit, occasional sharp point
            if beat_idx % 4 == 0:
                arm_l = "hip"
                arm_r = "point"
            else:
                sw = 0.35 * math.sin(self._g_walk_phase)
                arm_l = (0.25 + sw, 0.18, 0.35)
                arm_r = (0.25 - sw, 0.18, 0.35)
            head_bob = abs(math.sin(self._g_walk_phase)) * 0.032
        elif st == "beat_clap":
            # Aggressive clapping on 2 & 4 right beside Claude's starburst ear (or furious conducting!)
            expr = "tease" if (beat_idx % 2 == 1) else "smug"
            if (int(getattr(telem, "bar_index", 0) or 0) % 2) == 0:
                arm_l = "clap"
                arm_r = "clap"
            else:
                arm_l = "conduct"
                arm_r = "conduct"
            head_bob = -0.035 * math.exp(-beat_ph * 6.0)
        elif st == "metronome_shove":
            # Holding giant ticking walnut-and-brass metronome in front of Claude & pointing at it!
            expr = "smug"
            arm_l = (1.42, 0.14, 0.48)   # holding metronome base forward
            arm_r = "point"
        elif st == "chair_hoist":
            # Playful cartoon Whiplash threat: hoisting the folding metal chair high overhead!
            expr = "tease" if (beat_ph < 0.45) else "smug"
            shake = 0.14 * math.sin(t * 16.0)
            arm_l = (2.68 + shake, 0.30, 0.22)
            arm_r = (2.68 - shake, 0.30, 0.22)
            head_bob = 0.03 * math.sin(t * 12.0)
        elif st == "impressed_nod":
            # Rare cheeky approving nod on huge drop peak ("WAIT... OKAY, NOT BAD!")
            expr = "wink" if (beat_idx % 2 == 0) else "happy"
            arm_l = "hip"
            arm_r = "wave"
            head_bob = -0.045 * (0.5 + 0.5 * math.sin(beat_ph * 2.0 * math.pi))

        draw_gemma_3d(
            fb,
            cam,
            self._g_pos,
            yaw=self._g_yaw,
            pitch=self._g_pitch,
            roll=0.04 * math.sin(self._g_walk_phase) if st == "pace_stalk" else 0.0,
            scale=0.98,
            outfit="whiplash",
            expr=expr,
            arm_l=arm_l,
            arm_r=arm_r,
            head_bob=head_bob,
            hair_sway=hair_sway,
            light_dir=light_dir,
            point_lights=point_lights,
            t=t,
        )

        # --- Studio Props (interactive with Gemma's current comedy state!) ---
        # 1. Folding metal chair: either hoisted dramatically overhead by Gemma OR resting by the wall!
        if st == "chair_hoist":
            shake = 0.12 * math.sin(t * 16.0)
            R_g = rot_y(self._g_yaw)
            chair_pos = self._g_pos + R_g @ np.array([0.0, 1.56 + 0.05 * math.sin(t * 12.0), 0.12], F32)
            R_chair = R_g @ rot_euler(0.18, 0.35 + shake, 0.25 + shake * 0.7)
            self._props.draw_folding_chair(fb, cam, look, chair_pos, R_chair, light_dir, light_col, point_lights)
        else:
            self._props.draw_folding_chair(
                fb, cam, look, CHAIR_REST_POS, rot_y(CHAIR_REST_YAW), light_dir, light_col, point_lights,
            )

        # 2. Wooden side stool + Giant Glowing Ticking Metronome (on stool OR held up by Gemma!)
        self._props.draw_side_stool(fb, cam, look, light_dir, light_col, point_lights)
        if st == "metronome_shove":
            R_g = rot_y(self._g_yaw)
            m_pos = self._g_pos + R_g @ np.array([-0.22, 0.86 + 0.03 * math.sin(beat_ph * 6.28), 0.34], F32)
            R_m = R_g @ rot_euler(0.24, -0.05, 0.04 * math.sin(t * 5.0))
            self._props.draw_metronome(
                fb, cam, look, m_pos, R_m, 1.08, beat_idx, beat_ph, light_dir, light_col, point_lights,
            )
        else:
            self._props.draw_metronome(
                fb, cam, look, STOOL_POS + np.array([0.0, 0.65, 0.0], F32), rot_y(-0.55),
                1.05, beat_idx, beat_ph, light_dir, light_col, point_lights,
            )

    # -- atmospheric dust, sweat, sparks & fluttering score pages ----------
    def _draw_vfx_and_particles(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        point_lights: list,
        mode: str,
    ) -> None:
        st = fb.get_stamper()
        t = self.t

        # 1. Tumbling loose 3D ivory sheet-music pages fluttering in the spotlight!
        alive_pg = np.flatnonzero(self._pg_life > F32(0.0))
        for i in alive_pg.tolist():
            r = self._pg_rot[i]
            Rp = rot_euler(float(r[0]), float(r[1]), float(r[2]))
            vp = self._page_quad_v @ Rp.T + self._pg_pos[i][None, :]
            rasterize_triangles(
                fb, cam, vp, self._page_quad_t, self._page_quad_c, mat_ids=MAT_TERRAIN,
                cull_back=False, light_dir=light_dir, light_col=light_col,
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=point_lights,
                emissive=F32(0.14),
            )

        # 2. Comic flying 3D cyan-white anime sweat drops spraying off Claude!
        alive_sw = np.flatnonzero(self._sweat_life > F32(0.0))
        if len(alive_sw) > 0:
            p_sw = self._sweat_pos[alive_sw]
            v_sw = self._sweat_vel[alive_sw]
            frac = np.clip(self._sweat_life[alive_sw] / np.maximum(self._sweat_max[alive_sw], F32(0.05)), F32(0.0), F32(1.0))
            sw_col = np.array([0.66, 0.94, 1.00], F32)
            # Crisp teardrop tail + glossy droplet head
            tail_p = p_sw - v_sw * F32(0.042)
            draw_line_3d(
                fb, cam, tail_p, p_sw,
                sw_col[None, :] * (F32(0.65) + F32(0.35) * frac[:, None]),
                width_px=1.25, mat_id=MAT_GLOW, additive=False, alpha=0.86,
            )
            sx, sy, sd, ok = cam.project(p_sw)
            if ok.any():
                vi = np.flatnonzero(ok)
                r_px = np.clip(cam.pixel_radius(F32(0.042), sd[vi]), F32(0.85), F32(2.4))
                st.soft_splat(
                    fb, sx[vi], sy[vi], sd[vi] - F32(0.04), r_px,
                    np.array([0.85, 0.98, 1.00], F32)[None, :] * frac[vi, None],
                    additive=True, mat_id=MAT_GLOW, depth_test=True,
                )

        # 3. Golden drumstick & beat-clap impact sparks!
        alive_sp = np.flatnonzero(self._spk_life > F32(0.0))
        if len(alive_sp) > 0:
            p_sp = self._spk_pos[alive_sp]
            sx, sy, sd, ok = cam.project(p_sp)
            if ok.any():
                vi = np.flatnonzero(ok)
                fade = np.clip(self._spk_life[alive_sp[vi]] * F32(3.6), F32(0.0), F32(1.0))
                r_px = np.clip(cam.pixel_radius(F32(0.046), sd[vi]), F32(0.65), F32(1.8))
                st.soft_splat(
                    fb, sx[vi], sy[vi], sd[vi] - F32(0.04), r_px,
                    self._spk_col[alive_sp[vi]] * fade[:, None],
                    additive=True, mat_id=MAT_GLOW, depth_test=True,
                )

        # 4. Golden floating dust motes glowing inside the overhead chiaroscuro spotlight cone!
        dpos = self._dust_base + self._dust_amp * np.sin(F32(t) * self._dust_freq + self._dust_ph)
        dpos[:, 1] += F32(0.05 * self._kick_s)
        dsx, dsy, dsd, dok = cam.project(dpos)
        if dok.any():
            di = np.flatnonzero(dok)
            dp = dpos[di]
            # Brightest right inside the vertical spotlight beam!
            cone_r = F32(0.28) + np.clip((F32(4.15) - dp[:, 1]) / F32(4.15), F32(0.0), F32(1.0)) * F32(1.85)
            d_axis = np.hypot(dp[:, 0] - F32(SPOT_TARGET[0]), dp[:, 2] - F32(SPOT_TARGET[2]))
            in_cone = np.clip(F32(1.0) - np.square(d_axis / np.maximum(cone_r, F32(0.2))), F32(0.0), F32(1.0))
            tw = F32(0.55) + F32(0.45) * np.sin(F32(t * 1.9) + self._dust_ph[di, 0])
            bright = in_cone * tw * F32(0.75 if mode == "blocks" else 0.58)
            vis = bright > F32(0.08)
            if vis.any():
                vi = np.flatnonzero(vis)
                r_px = np.clip(cam.pixel_radius(self._dust_r[di[vi]], dsd[di[vi]]), F32(0.50), F32(1.45))
                st.soft_splat(
                    fb, dsx[di[vi]], dsy[di[vi]], dsd[di[vi]], r_px,
                    look["dust_col"][None, :] * bright[vi, None],
                    additive=True, mat_id=MAT_GLOW, depth_test=True,
                )

    # -- main render entry -------------------------------------------------
    def render(self, cv, mode: str = "ascii", telem: Telemetry | None = None):
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        H, W = max(2, cv.h * 2), max(1, cv.w)
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        fb = self._fb

        if self._cam_cut_pending:
            self._held = None
            self._cam_cut_pending = False

        look_key = self._look_key()
        look = LOOKS[look_key]
        t = self.t
        cam = self._update_camera(W, H)

        spot_gain = 1.0 + 0.06 * float(self._drift_spot.value()) + 0.14 * self._snare_s + 0.10 * self._kick_s
        light_dir = normalize3((0.14, 0.94, 0.31))
        light_col = look["spot_col"] * F32(0.95 * spot_gain)

        # Key chiaroscuro overhead tungsten light + warm front fill for faces + subtle terracotta glow!
        point_lights = [
            (SPOT_ORIGIN + np.array([0.0, -0.35, 0.0], F32), look["spot_col"] * F32(1.45 * spot_gain), 5.4),
            (np.array([0.65, 1.95, 1.95], F32), look["fill_col"] * F32(1.05) + np.array([0.28, 0.22, 0.14], F32), 4.8),
            (self._kit.throne_world + np.array([0.0, 1.28, 0.12], F32), np.array([0.45, 0.20, 0.10], F32), 2.2),
        ]
        if look["accent_light"] is not None:
            point_lights.append((np.array([2.2, 2.1, -1.8], F32), look["accent_light"] * F32(0.85), 4.8))

        # 1. Analytic Chiaroscuro Rehearsal Studio (slatted wood / velvet drapes / midnight panels + floor reflections)
        render_studio_room(
            fb, cam, look, t, spot_gain=spot_gain,
            kick_env=self._kick_s, snare_env=self._snare_s,
            gemma_pos=self._g_pos, mode=mode,
        )

        # 2. Overhead Spotlight Rig & Brass Sheet-Music Stand
        self._props.draw_overhead_rig(fb, cam, look, light_dir, light_col, point_lights, spot_gain)
        self._props.draw_music_stand(
            fb, cam, look, light_dir, light_col, point_lights,
            flutter=self._kick_s * 0.5 + self._chaos_s * 0.5,
        )

        # 3. Full 3D Acoustic Drum Kit (bass flex, chrome snare, toms, wobbling cymbals!)
        self._kit.draw(
            fb, cam, look_key, look, light_dir, light_col, point_lights,
            kick_env=self._kick_s, snare_env=self._snare_s, hat_env=self._hat_s, t=t,
        )

        # 4. Stick-Body Claude Trying His Absolute Best on the Drums!
        beat_ph = _safe_float(getattr(telem, "beat_phase", 0.0), 0.0, 0.0, 1.0)
        self._draw_drumming_claude(fb, cam, look, light_dir, point_lights, beat_ph)

        # 5. Reference-Accurate Smug Gemma-chan Teasing Him + Interactive Props (Chair / Metronome)!
        self._draw_teasing_gemma_and_props(fb, cam, look, telem, light_dir, light_col, point_lights)

        # 6. Overhead Volumetric Spotlight Cone + Floating Dust Motes + Sweat Drops + Sparks + Loose Pages!
        self._props.draw_volumetric_spotlight(fb, cam, look, spot_gain, self._energy_s, mode)
        self._draw_vfx_and_particles(fb, cam, look, light_dir, light_col, point_lights, mode)

        # 7. StasisKit-grade Post-Processing: warm tungsten bloom, filmic tonemap, chiaroscuro vignette!
        rgb = add_bloom(
            fb.rgb,
            threshold=0.76,
            strength=0.30 if mode == "blocks" else 0.17,
            radius=2,
        )
        rgb = tonemap_soft(rgb, exposure=look["exposure"])
        rgb = apply_vignette(rgb, strength=look["vignette"])
        fb.rgb[:] = rgb

        # 8. Semantic StasisKit-grade ASCII / Half-Block Blit + Temporal Hysteresis
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.25,
            gamma=0.90,
            floor=0.052,
            bgfill=0.34,
        )
        self.draw_overlay(cv, telem)

    # -- tasteful music-synced Whiplash cinema subtitle --------------------
    def draw_overlay(self, cv, telem: Telemetry):
        w, h = cv.w, cv.h
        if w < 56 or h < 16 or not self._caption_text:
            return

        # Smooth entrance fade over 0.35s, stays rock-steady while active
        fade = clamp(self._caption_age / 0.35, 0.0, 1.0)
        if fade <= 0.05:
            return

        look = LOOKS[self._look_key()]
        acc = look["caption_accent"]
        text_col = (0.98 * fade, 0.95 * fade, 0.88 * fade)
        quote_col = (acc[0] * fade, acc[1] * fade, acc[2] * fade)

        # Place cleanly 2 rows above the 2-row bottom HUD (y = h - 4)
        y = h - 4
        if y <= 2:
            return

        raw = f'"{self._caption_text}"'
        max_len = min(w - 6, 54)
        if len(raw) > max_len:
            raw = raw[: max_len - 1] + '"'
        pill_w = len(raw) + 4

        # Check if app companion speech bubble is currently visible on bottom-left; shift right cleanly if so!
        x = (w - pill_w) // 2
        app = self.app
        if app is not None:
            sp = getattr(app, "speech", None)
            if sp is not None and getattr(sp, "text", ""):
                # Avoid bottom-left companion speech bubble zone (x < 56) when wide enough
                if w >= 108:
                    x = min(w - pill_w - 3, max(x, 58))
                else:
                    return  # Yield cleanly to companion bubble on narrower terminals!

        cv.shade(x, y, pill_w, 1, factor=0.20, tint=acc, tint_amt=0.05 * fade)
        cv.fill(x, y, pill_w, 1, " ")
        cv.put(x + 1, y, "·", quote_col)
        cv.text(x + 2, y, raw, text_col)
        cv.put(x + pill_w - 2, y, "·", quote_col)
