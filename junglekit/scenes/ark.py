# SPDX-License-Identifier: AGPL-3.0-or-later
"""Space Ark Descent — endless procedural 3D StasisKit ark surveying a living exoplanet.

The colossal generation Ark from StasisKit (glowing ribbed-glass Hydroponics Dome,
Forward Viewport prow, flank stasis-bay windows, roaring stern & ventral hover-descent
thrusters, and sweeping volumetric scanner cones) flies endlessly forward across a
non-repeating streamed procedural exoplanet:
  * Seeded forward-streaming BiomeZone geology & flora engine (emerald river valleys,
    towering terracotta canyon mesas, bioluminescent mushroom groves, serene mirror
    lakes, misty snow-capped highland plateaus, and open flat landing clearings).
  * Procedural Landing-Survey State Machine (cruise -> approach -> descend_scan ->
    liftoff) synced organically with candidate clearings & musical sections/drops.
  * Evolving procedural weather (passing cloud fronts, rolling mist swells, rain/spore/
    snow squalls, snare lightning, crepuscular sunbeams, aurora swells).
  * Seeded Procedural Cinematographer directing 6 varied camera framing styles synced
    to Ark survey states & musical phrases (never a rigid repeating timer).
"""

from __future__ import annotations

import math

import numpy as np

from ..util import Drift
from .base import Scene
from ._gfx3d import (
    Camera3D,
    FrameBuffer3D,
    MAT_FLAME,
    MAT_GLOW,
    MAT_SKY,
    MAT_SNOW,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WATER,
    add_bloom,
    apply_height_fog,
    apply_vignette,
    blit_semantic,
    draw_line_3d,
    draw_volumetric_beam_3d,
    rasterize_triangles,
    tonemap_soft,
)
from .ark_mesh import ark_rotation_matrix, build_ark_mesh, transform_points
from .ark_sky import ExoSky, LOOKS, VARIANTS, VARIANT_LABELS
from .ark_world import (
    BIOMES,
    WATER_LEVEL,
    build_world,
    gather_dancing_creatures,
    gather_dancing_flora,
    gather_sky_gliders,
    raymarch_terrain,
    sample_height,
    world_to_grid,
)

F32 = np.float32
U8 = np.uint8

_SHOT_KINDS = (
    "hero_establish",
    "ground_up_clearing",
    "thruster_chase",
    "prow_panoramic",
    "high_orbital_survey",
    "wingtip_flyby",
)


class ArkScene(Scene):
    """Colossal 3D Space Ark surveying an endless non-repeating dancing exoplanet."""

    key = "ark"
    title = "Space Ark Descent"
    subtitle = "generation ark scanning a living world to land"
    default_genre = "atmospheric"
    kind = "pixels"
    variants = VARIANTS
    variant_labels = VARIANT_LABELS

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        world_seed = 42 if seed is None else int(seed)
        self._seed = world_seed
        self._mesh = build_ark_mesh()
        self._ark_cols = self._mesh.colors.copy()
        self._ark_em = np.zeros_like(self._ark_cols)
        self._world = build_world(world_seed, variant=VARIANTS[0])
        self._sky = ExoSky(world_seed)
        self._fb: FrameBuffer3D | None = None
        self._cam: Camera3D | None = None
        self._held = None
        self._last_mode = None
        self._init_procedural_state()

    def _init_procedural_state(self):
        """Initialize seeded Ark state machine, evolving weather Drifts, and camera director."""
        v_idx = self.variant % len(VARIANTS)
        s = self._seed + v_idx * 4099
        self._prng = np.random.default_rng(s)

        # Smooth non-repeating Drift fields for evolving weather & flight breath
        self._cloud_drift = Drift(period=22.0, seed=s + 11)
        self._squall_drift = Drift(period=24.0, seed=s + 23)
        self._mist_drift = Drift(period=19.0, seed=s + 37)
        self._beam_drift = Drift(period=17.0, seed=s + 53)
        self._aurora_drift = Drift(period=25.0, seed=s + 71)
        self._lat_drift = Drift(period=17.0, seed=s + 89)
        self._cam_drift = Drift(period=13.0, seed=s + 101)

        # Ark Landing-Survey State Machine
        # States: "cruise" | "approach" | "descend_scan" | "liftoff"
        self._flight_z = 24.0
        self._speed = 8.6
        self._ark_state = "approach"
        self._state_t = 0.0
        self._scan_duration = 5.4
        self._target_zone = None
        self._target_clearing = (self._world.valley_x(36.0) + 14.0, 36.0, 18.5)
        self._hover_blend = 0.25      # 0 = cruise alt, 1 = low scan hover
        self._liftoff_boost = 0.0     # surges rear thrusters & nose pitch on climb-out
        self._ark_pos = np.array([self._world.valley_x(24.0), 24.0, 24.0], F32)
        self._ark_yaw = 0.0
        self._ark_pitch = 0.0
        self._ark_roll = 0.0

        # Weather & lightning trackers
        self._lightning = 0.0
        self._last_snare_hits = -1
        self._bolt_seed = 0
        self._last_section = ""
        self._last_track = -1
        self._was_drop = False

        # Procedural Camera Director
        self._shot_id = 0
        self._shot_kind = "hero_establish"
        self._shot_t = 0.0
        self._shot_dur = 9.5
        self._shot_side = -1.0        # -1 port, +1 starboard
        self._shot_dist = 1.0         # organic framing scale multiplier
        self._shot_alt = 0.0          # organic elevation trim
        self._shot_orbit_v = 0.34     # smooth pan velocity
        self._shot_fov = 56.0
        self._last_shot_id = -1

        # Grab opening clearing cleanly
        cands = self._world.upcoming_clearings(self._flight_z - 5.0, self._flight_z + 75.0)
        if cands:
            z0, cx, cz, cr = cands[0]
            self._target_zone = z0
            self._target_clearing = (cx, cz, cr)

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self):
        self._held = None
        self._last_shot_id = -1

    def on_exit(self):
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._cam = None
        self._held = None
        self._img = None

    def on_variant(self):
        vname = VARIANTS[self.variant % len(VARIANTS)]
        self._world.reset(vname)
        self._init_procedural_state()
        self._held = None

    def resize(self, w, h):
        H, W = max(2, h * 2), max(1, w)
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        self._held = None

    def keep_clear(self):
        return None

    def _current_look(self) -> dict:
        return LOOKS[VARIANTS[self.variant % len(VARIANTS)]]

    # -- procedural landing-search state machine & camera director ---------
    def _pick_next_shot(self, telem):
        """Procedurally direct the next camera shot synced to Ark state & music mood."""
        rng = self._prng
        prev = self._shot_kind
        st = self._ark_state
        is_drop = bool(telem.is_drop) if telem is not None else False
        is_brk = bool(telem.is_breakdown) if telem is not None else False

        if st == "descend_scan":
            pool = ["ground_up_clearing", "high_orbital_survey", "hero_establish", "prow_panoramic"]
            weights = [0.38, 0.28, 0.22, 0.12]
        elif st == "liftoff" or is_drop:
            pool = ["thruster_chase", "wingtip_flyby", "hero_establish", "prow_panoramic", "high_orbital_survey"]
            weights = [0.34, 0.24, 0.18, 0.14, 0.10]
        elif is_brk:
            pool = ["hero_establish", "prow_panoramic", "high_orbital_survey", "ground_up_clearing"]
            weights = [0.34, 0.28, 0.22, 0.16]
        else:
            pool = list(_SHOT_KINDS)
            weights = [0.22, 0.18, 0.22, 0.14, 0.14, 0.10]

        # Avoid picking the exact same camera framing twice in a row
        pairs = [(k, w) for k, w in zip(pool, weights) if k != prev]
        ks = [p[0] for p in pairs]
        ws = np.array([p[1] for p in pairs], dtype=np.float64)
        ws /= ws.sum()
        self._shot_kind = ks[int(rng.choice(len(ks), p=ws))]
        self._shot_id += 1
        self._shot_t = 0.0
        self._shot_dur = float(rng.uniform(7.5, 14.5))
        self._shot_side = -1.0 if rng.random() < 0.52 else 1.0
        self._shot_dist = float(rng.uniform(0.90, 1.15))
        self._shot_alt = float(rng.uniform(-2.0, 2.8))
        self._shot_orbit_v = float(rng.uniform(0.24, 0.48)) * (1.0 if rng.random() < 0.5 else -1.0)
        self._shot_fov = float(rng.uniform(54.0, 61.0))

    def _step_state_machine(self, dt: float, telem):
        """Advance the Ark's procedural landing-survey state machine along the endless world."""
        self._state_t += dt
        section_changed = False
        drop_onset = False
        is_brk = False
        if telem is not None:
            sec = getattr(telem, "section", "")
            trk = getattr(telem, "track_index", -1)
            if (self._last_section and sec != self._last_section) or (self._last_track >= 0 and trk != self._last_track):
                section_changed = True
            self._last_section = sec
            self._last_track = trk
            is_drop = bool(telem.is_drop)
            drop_onset = is_drop and not self._was_drop
            self._was_drop = is_drop
            is_brk = bool(telem.is_breakdown)

        st = self._ark_state
        if st == "cruise":
            target_speed = 11.4 + 1.8 * math.sin(self.t * 0.17)
            want_hover = 0.0
            self._liftoff_boost = max(0.0, self._liftoff_boost - dt * 0.8)
            # Scan ahead for the next unexplored candidate landing clearing!
            cands = self._world.upcoming_clearings(self._flight_z + 18.0, self._flight_z + 68.0)
            for q, cx, cz, cr in cands:
                if not q.clearing_scanned:
                    self._target_zone = q
                    self._target_clearing = (cx, cz, cr)
                    self._ark_state = "approach"
                    self._state_t = 0.0
                    break
        elif st == "approach":
            cx, cz, cr = self._target_clearing
            dz_rem = cz - self._flight_z
            target_speed = max(3.6, min(9.8, 3.2 + max(0.0, dz_rem) * 0.14))
            want_hover = max(0.0, min(1.0, 1.0 - max(0.0, dz_rem) / 36.0))
            if dz_rem <= 7.5:
                self._ark_state = "descend_scan"
                self._state_t = 0.0
                self._scan_duration = float(self._prng.uniform(4.8, 7.8))
                if self._target_zone is not None:
                    self._target_zone.clearing_scanned = True
                # Often cut to an iconic ground-up or survey camera when beginning a landing scan!
                if self._shot_t > 3.2 and self._prng.random() < 0.72:
                    self._pick_next_shot(telem)
        elif st == "descend_scan":
            # Hover low & crawl gently over the clearing sweeping volumetric scanner cones!
            target_speed = 1.6 if is_brk else 2.2
            want_hover = 1.0
            done_time = self._state_t >= self._scan_duration
            # Musical drop onset after minimum 3.5s scan triggers a dramatic liftoff surge!
            done_music = (self._state_t >= 3.5) and (drop_onset or section_changed)
            if done_time or done_music:
                self._ark_state = "liftoff"
                self._state_t = 0.0
                self._liftoff_boost = 1.0
                if self._shot_t > 2.8 and self._prng.random() < 0.70:
                    self._pick_next_shot(telem)
        else:  # "liftoff"
            target_speed = 12.2
            want_hover = 0.0
            self._liftoff_boost = max(0.0, 1.0 - self._state_t / 3.4)
            if self._state_t >= 3.2:
                self._ark_state = "cruise"
                self._state_t = 0.0

        # Smooth inertia on flight speed & hover altitude blend
        self._speed += (target_speed - self._speed) * min(1.0, dt * 1.45)
        self._hover_blend += (want_hover - self._hover_blend) * min(1.0, dt * 1.15)
        self._flight_z += self._speed * dt

        # Stream new endless terrain & flora rows ahead as the Ark glides forward!
        self._world.ensure_streamed(self._flight_z)

        # Procedural camera director timing (organic durations + musical phrase cues)
        self._shot_t += dt
        if self._shot_t >= self._shot_dur or (self._shot_t >= 5.2 and (section_changed or drop_onset) and self._prng.random() < 0.65):
            self._pick_next_shot(telem)

    def _compute_ark_pose(self, t: float, telem):
        """Compute Space Ark 3D position & aerodynamic attitude along the endless valley."""
        z_pos = self._flight_z
        vc = self._world.valley_x(z_pos)
        cx_t, cz_t, _cr = self._target_clearing

        # Steer smoothly toward clearing center during approach/scan, else glide along valley
        cl_pull = self._hover_blend * math.exp(-((z_pos - cz_t) / 48.0) ** 2)
        lat_sway = 4.2 * self._lat_drift.value()
        ark_x = vc + (cx_t - vc) * (0.72 * cl_pull) + lat_sway * (1.0 - 0.65 * cl_pull)

        # Finite-difference heading & banking curvature from the non-repeating valley spine
        dz_s = 5.0
        vc_a = self._world.valley_x(z_pos + dz_s)
        vc_b = self._world.valley_x(z_pos - dz_s)
        dx_dz = (vc_a - vc_b) / (2.0 * dz_s)
        curv = (vc_a - 2.0 * vc + vc_b) / (dz_s * dz_s)

        ground_h = sample_height(self._world, ark_x, z_pos)
        ground_ahead = sample_height(self._world, ark_x + dx_dz * 14.0, z_pos + 14.0)

        # Altitude: cruises high over canyons & lakes (~28m), descends low (~17m) to scan clearings!
        cruise_alt = max(ground_h + 20.5, 27.5)
        scan_alt = max(ground_h + 14.2, 19.2)
        music_float = 0.45 * math.sin(t * 0.85) + 0.35 * float(telem.pad_env) - 0.20 * float(telem.kick_env)
        ark_y = cruise_alt * (1.0 - self._hover_blend) + scan_alt * self._hover_blend + 2.8 * self._liftoff_boost + music_float

        yaw = math.atan2(dx_dz, 1.0) + 0.05 * self._lat_drift.value()
        climb_slope = max(-0.22, min(0.24, (ground_ahead - ground_h) * 0.014))
        pitch = -0.06 * self._hover_blend + 0.11 * self._liftoff_boost + climb_slope + 0.02 * math.sin(t * 0.65)
        roll = max(-0.26, min(0.26, -curv * 10.5 + 0.04 * math.sin(t * 0.48)))

        self._ark_pos = np.array([ark_x, ark_y, z_pos], F32)
        self._ark_yaw = yaw
        self._ark_pitch = pitch
        self._ark_roll = roll

    def _compute_weather_state(self, look: dict, t: float) -> dict:
        """Synthesize genuinely evolving procedural weather blending variant climate + live biome + Drifts."""
        za, zb, bt = self._world.biome_blend_at(self._flight_z)
        ba, bb = BIOMES[za.name], BIOMES[zb.name]
        w_a, w_b = 1.0 - bt, bt

        # Drifting cloud fronts & occasional passing squalls!
        c_wave = 0.5 + 0.5 * self._cloud_drift.value()       # 0..1 smooth passing front
        sq_raw = 0.5 + 0.5 * self._squall_drift.value()      # 0..1 occasional storm front
        m_wave = 0.5 + 0.5 * self._mist_drift.value()
        b_wave = 0.5 + 0.5 * self._beam_drift.value()
        a_wave = 0.5 + 0.5 * self._aurora_drift.value()

        # Squall intensity: persistent in monsoon (with clear breaks!), passing fronts in other variants!
        if look["weather"] == "rain":
            squall = max(0.10, min(1.0, 0.25 + 0.80 * sq_raw))
        else:
            # Passing rain/snow squall rolls in organically when sq_raw rises above 0.54!
            squall = max(0.0, min(0.88, (sq_raw - 0.54) * 2.15))

        cloud_cover = max(0.16, min(0.86, look["cloud_cover"] * 0.65 + 0.42 * c_wave + 0.22 * squall))
        cloud_alpha = max(0.26, min(0.92, look["cloud_alpha"] * 0.75 + 0.25 * c_wave + 0.20 * squall))

        # Biome-driven horizon tint, mist swell & aurora swell!
        mist_tint = ba["mist_tint"] * w_a + bb["mist_tint"] * w_b
        mist_mul = ba["mist_mul"] * w_a + bb["mist_mul"] * w_b
        aurora_add = ba["aurora_add"] * w_a + bb["aurora_add"] * w_b

        mist_col = np.clip(look["mist_col"] * mist_tint * F32(1.0 - 0.28 * squall), 0.02, 1.0)
        mist_density = look["mist_density"] * mist_mul * (0.78 + 0.46 * m_wave + 0.35 * squall)

        # Aurora swells organically in twilight/highland AND over biolum_grove / highland_plateaus!
        aurora_lvl = min(1.15, look["aurora"] * (0.65 + 0.55 * a_wave) + aurora_add * (0.45 + 0.55 * a_wave))
        # Crepuscular sunbeams shine when clouds part & sun is bright!
        sunbeams = max(0.0, (1.0 - squall * 1.4) * (0.35 + 0.65 * b_wave) * (1.0 - 0.4 * abs(cloud_cover - 0.48)))

        # Ringed planet visibility breathes dynamically as storm decks pass or break open!
        base_pvis = float(look.get("planet_vis", 1.0))
        planet_vis = max(0.18, min(1.0, base_pvis * (1.12 - 0.65 * squall) + (0.28 * (1.0 - squall) if look["weather"] == "rain" else 0.0)))

        # Slow subtle celestial drift of the ringed planet across minutes
        p0 = look["planet_dir"]
        dp_az = 0.10 * math.sin(t * 0.018)
        ca, sa = math.cos(dp_az), math.sin(dp_az)
        p_drift = np.array([p0[0] * ca + p0[2] * sa, p0[1] + 0.025 * math.cos(t * 0.013), -p0[0] * sa + p0[2] * ca], F32)
        p_drift /= max(1e-6, float(np.linalg.norm(p_drift)))

        # Active weather particle type can temporarily shift to rain during a passing squall or snow on highland plateaus!
        active_precip = look["weather"]
        if za.name == "highland_plateaus" and squall > 0.25:
            active_precip = "snow"
        elif squall > 0.45 and active_precip != "snow":
            active_precip = "rain"

        return dict(
            cloud_cover=cloud_cover,
            cloud_alpha=cloud_alpha,
            squall=squall,
            mist_col=mist_col,
            mist_density=mist_density,
            horizon_tint=mist_tint,
            aurora=aurora_lvl,
            sunbeams=sunbeams,
            planet_vis=planet_vis,
            planet_dir=p_drift,
            stars=look["stars"] * (1.0 - 0.55 * squall) + (0.25 * aurora_add),
            wind_x=0.85 + 0.65 * squall,
            wind_z=0.40 + 0.35 * c_wave,
            precip=active_precip,
            biome_name=za.name,
        )

    def update(self, dt: float, telem=None):
        super().update(dt, telem)
        dt = max(0.0, min(0.25, float(dt)))

        # Step smooth procedural Drift fields
        self._cloud_drift.step(dt)
        self._squall_drift.step(dt)
        self._mist_drift.step(dt)
        self._beam_drift.step(dt)
        self._aurora_drift.step(dt)
        self._lat_drift.step(dt)
        self._cam_drift.step(dt)

        # Advance Ark landing-search state machine & stream endless world
        self._step_state_machine(dt, telem)

        # Storm lightning triggered on snares during monsoon OR passing rain squalls!
        look = self._current_look()
        sq_prob = look["lightning"] + max(0.0, (0.5 + 0.5 * self._squall_drift.value() - 0.68) * 2.5)
        if sq_prob > 0.25 and telem is not None:
            snare_hit = (telem.snare_hits != self._last_snare_hits) and (self._last_snare_hits >= 0)
            self._last_snare_hits = telem.snare_hits
            if (snare_hit and telem.snare_env > 0.48) or telem.snare_env > 0.82:
                if self._lightning < 0.35:
                    self._lightning = min(1.0, (0.68 + 0.35 * float(telem.snare_env)) * min(1.0, sq_prob))
                    self._bolt_seed += 1
        self._lightning = max(0.0, self._lightning - dt * 2.8)

    # -- procedural cinematographer ----------------------------------------
    def _build_camera(self, H: int, W: int, t: float, telem) -> Camera3D:
        """Procedurally directed 6-style cinematographer synced to Ark state & terrain clearance."""
        ax, ay, az = float(self._ark_pos[0]), float(self._ark_pos[1]), float(self._ark_pos[2])
        cy, sy = math.cos(self._ark_yaw), math.sin(self._ark_yaw)
        fx, fz = sy, cy
        rx, rz = cy, -sy

        u = min(1.0, self._shot_t / max(1.0, self._shot_dur))
        side = self._shot_side
        d_sc = self._shot_dist
        alt_o = self._shot_alt
        kick_shake = 0.14 * float(telem.kick_env)
        drift = 0.8 * self._cam_drift.value()
        kind = self._shot_kind

        if kind == "hero_establish":
            # Sweeping 3/4 wide side-establishing vista (Ark + glowing dome + scanner + biome + planet!)
            orbit = (u - 0.5) * self._shot_orbit_v
            dist_side = side * (31.5 * d_sc + 3.0 * math.sin(u * math.pi))
            dist_back = -35.5 * d_sc + 10.0 * orbit
            cam_x = ax + rx * dist_side + fx * dist_back
            cam_z = az + rz * dist_side + fz * dist_back
            gh = sample_height(self._world, cam_x, cam_z)
            cam_y = max(gh + 7.5, ay - 0.5 + alt_o + 2.0 * math.sin(u * math.pi)) + kick_shake
            tgt = (ax + fx * 3.5 - rx * side * 2.2, ay - 3.4, az + fz * 3.5 - rz * side * 2.2)
            fov = self._shot_fov
            roll = 0.022 * math.sin(t * 0.45) + 0.015 * drift
        elif kind == "ground_up_clearing":
            # Dramatic low ground-level front-3/4 upward vista from the open valley floor!
            cl_x, cl_z, _cr = self._target_clearing
            cam_x = ax + rx * (side * 28.5 * d_sc) + fx * (31.5 * d_sc) + 3.2 * math.sin(u * math.pi)
            cam_z = az + rz * (side * 28.5 * d_sc) + fz * (31.5 * d_sc) - 4.0 * u
            gh = max(WATER_LEVEL + 0.6, sample_height(self._world, cam_x, cam_z))
            # If terrain wall rises high at this lateral side, pull camera smoothly into the open valley center!
            if gh > ay - 10.0:
                vc_c = self._world.valley_x(cam_z)
                cam_x = 0.25 * cam_x + 0.75 * vc_c
                gh = max(WATER_LEVEL + 0.6, sample_height(self._world, cam_x, cam_z))
            cam_y = min(ay - 7.5, gh + 3.1) + 0.16 * math.sin(t * 1.4) + kick_shake * 0.35
            # Only bias aim toward clearing when clearing is actually nearby (keeps entire Ark centered!)
            cl_near = 0.24 if abs(az - cl_z) < 28.0 else 0.0
            tx = ax * (1.0 - cl_near) + cl_x * cl_near
            tz = az * (1.0 - cl_near) + cl_z * cl_near
            ty = 0.74 * ay + 0.26 * (gh + 2.4)
            tgt = (tx, ty, tz)
            fov = 58.0
            roll = 0.018 * math.sin(t * 0.35)
        elif kind == "thruster_chase":
            # Dynamic rear-quarter chase gliding behind roaring cyan plasma plumes & glowing dome!
            sway = math.sin(u * math.pi * 1.1 - 0.25)
            dist_side = side * (19.5 * d_sc) * (0.65 + 0.44 * sway)
            dist_back = -39.5 * d_sc + 4.0 * math.cos(u * math.pi)
            cam_x = ax + rx * dist_side + fx * dist_back
            cam_z = az + rz * dist_side + fz * dist_back
            gh = sample_height(self._world, cam_x, cam_z)
            cam_y = max(gh + 9.0, ay + 8.4 + alt_o - 1.5 * math.sin(u * math.pi)) + kick_shake
            tgt = (ax + fx * 12.0 - rx * side * 1.6, ay - 2.6, az + fz * 12.0 - rz * side * 1.6)
            fov = 58.0
            roll = -0.052 * sway * side + self._ark_roll * 0.30
        elif kind == "prow_panoramic":
            # Sweeping ahead-3/4 aerial vista looking back past the golden Forward Viewport prow & dome!
            orbit = (u - 0.5) * self._shot_orbit_v
            dist_side = side * (30.0 * d_sc)
            dist_fwd = 36.0 * d_sc - 8.0 * orbit
            cam_x = ax + rx * dist_side + fx * dist_fwd
            cam_z = az + rz * dist_side + fz * dist_fwd
            gh = sample_height(self._world, cam_x, cam_z)
            cam_y = max(gh + 8.5, ay + 3.2 + alt_o + 2.2 * math.cos(u * math.pi)) + kick_shake
            tgt = (ax - fx * 3.0, ay - 3.0, az - fz * 3.0)
            fov = 56.0
            roll = 0.025 * drift
        elif kind == "high_orbital_survey":
            # Elevated cinematic crane survey looking across the glowing glass dome, wings & sky horizon!
            ang = u * 0.80 * side + 0.38 * side
            rad_o = 39.0 * d_sc
            cam_x = ax + rx * (math.sin(ang) * rad_o) + fx * (-math.cos(ang) * rad_o)
            cam_z = az + rz * (math.sin(ang) * rad_o) + fz * (-math.cos(ang) * rad_o)
            gh = sample_height(self._world, cam_x, cam_z)
            cam_y = max(gh + 12.0, ay + 10.5 + 0.5 * alt_o) + kick_shake
            tgt = (ax + fx * 8.5, ay - 3.6, az + fz * 8.5)
            fov = 58.0
            roll = -0.024 * side
        else:  # "wingtip_flyby"
            # Dramatic close lateral tracking shot skimming past the wingtip beacon & hull flanks!
            slide = (u - 0.45) * 26.0
            dist_side = side * (25.5 * d_sc)
            cam_x = ax + rx * dist_side + fx * (-8.0 + slide * 0.55)
            cam_z = az + rz * dist_side + fz * (-8.0 + slide * 0.55)
            gh = sample_height(self._world, cam_x, cam_z)
            cam_y = max(gh + 7.5, ay + 1.5 + 0.6 * alt_o) + kick_shake
            tgt = (ax + fx * 8.0, ay - 2.2, az + fz * 8.0)
            fov = 60.0
            roll = 0.040 * side * (0.5 - u)

        pos = (cam_x, cam_y, cam_z)
        if self._cam is None:
            self._cam = Camera3D(pos=pos, target=tgt, fov_deg=fov, roll=roll, W=W, H=H, near=0.35)
        else:
            self._cam.update(pos=pos, target=tgt, fov_deg=fov, roll=roll, W=W, H=H)
        return self._cam

    # -- terrain & water shading -------------------------------------------
    def _render_terrain_and_water(self, fb: FrameBuffer3D, cam: Camera3D,
                                  rx: np.ndarray, ry: np.ndarray, rz: np.ndarray,
                                  look: dict, ws: dict, scan1: np.ndarray, scan2: np.ndarray,
                                  scan_rad: float, t: float, telem):
        """Raymarch endless streamed 3D terrain + water shaded by per-row biome table & lighting."""
        world = self._world
        hit = raymarch_terrain(world, cam.pos, rx, ry, rz)
        rgb_flat = fb.rgb.reshape(-1, 3)
        z_flat = fb.zbuf.reshape(-1)
        mat_flat = fb.matbuf.reshape(-1)

        rfx, rfy, rfz = rx.ravel(), ry.ravel(), rz.ravel()
        cf0, cf1, cf2 = F32(cam.fwd[0]), F32(cam.fwd[1]), F32(cam.fwd[2])
        cos_fwd = rfx * cf0 + rfy * cf1 + rfz * cf2

        squall = float(ws["squall"])
        sdir = look["sun_dir"]
        sd0, sd1, sd2 = F32(sdir[0]), F32(sdir[1]), F32(sdir[2])
        scol = look["sun_col"] * F32(look["sun_strength"] * (1.0 - 0.52 * squall))
        amb_sky = look["amb_sky"] * F32(1.0 - 0.25 * squall)
        amb_gnd = look["amb_gnd"] * F32(1.0 - 0.25 * squall)
        flash = F32(self._lightning * 0.72)

        # Climate tint subtly harmonizes streamed biome albedos with variant mood
        climate_tint = np.clip(look["amb_sky"] * F32(1.6) + look["sun_col"] * F32(0.55) + F32(0.35), F32(0.45), F32(1.15))

        ark_x, ark_y, ark_z = float(self._ark_pos[0]), float(self._ark_pos[1]), float(self._ark_pos[2])
        cy_a, sy_a = math.cos(self._ark_yaw), math.sin(self._ark_yaw)
        s1x, s1z = float(scan1[0]), float(scan1[2])
        s2x, s2z = float(scan2[0]), float(scan2[2])

        # ---- 1. SHADE STREAMED BIOME TERRAIN PIXELS ----
        t_idx = hit["terrain_idx"]
        if len(t_idx):
            wx = hit["terrain_wx"]
            wy = hit["terrain_wy"]
            wz = hit["terrain_wz"]
            z_cam = hit["terrain_t"] * cos_fwd[t_idx]

            slot, col_i = world_to_grid(world, wx, wz)
            gx = world.hmap.shape[1]
            fg = slot * gx + col_i
            f0, f1 = F32(0.0), F32(1.0)
            far_lod = np.minimum(np.maximum((z_cam - F32(22.0)) * F32(1.0 / 42.0), f0), f1)
            nrm = world.nmap.reshape(-1, 3)[fg]
            slp = world.slope.ravel()[fg]
            if (far_lod > F32(0.01)).any():
                fi = np.flatnonzero(far_lod > F32(0.01))
                fl = far_lod[fi]
                inv_fl = f1 - fl
                fg_f = fg[fi]
                nrm[fi] = nrm[fi] * inv_fl[:, None] + world.nmap_far.reshape(-1, 3)[fg_f] * fl[:, None]
                slp[fi] = slp[fi] * inv_fl + world.slope_far.ravel()[fg_f] * fl
            clr = world.clearing.ravel()[fg]
            brd = world.broad.ravel()[fg]
            det = world.detail.ravel()[fg]
            vns = world.veins.ravel()[fg]

            # Per-row streamed biome palette (sparse-indexed where weights > 0 -> saves huge (N,3) gathers!)
            ga = world.row_ground_a[slot]
            gb = world.row_ground_b[slot]
            snow_h = world.row_snow_h[slot]
            vstr = world.row_vein_str[slot]
            terr = world.row_terrace[slot]

            k_det = np.minimum(np.maximum(F32(1.05) - z_cam * F32(0.024), f0), f1)
            macro = brd * F32(0.84) + (F32(0.5) + (det - F32(0.5)) * k_det) * F32(0.16)

            alb = ga + (gb - ga) * macro[:, None]
            has_clr = clr > F32(1e-3)
            if has_clr.any():
                ci = np.flatnonzero(has_clr)
                alb[ci] += (world.row_clearing[slot[ci]] - alb[ci]) * (clr[ci] * F32(0.75))[:, None]

            ridge_t = np.minimum(np.maximum((wy - F32(9.0)) * F32(0.11), f0), F32(0.78))
            has_rdg = ridge_t > F32(1e-3)
            if has_rdg.any():
                ri = np.flatnonzero(has_rdg)
                alb[ri] += (world.row_ridge[slot[ri]] - alb[ri]) * ridge_t[ri, None]

            cliff_t = np.minimum(np.maximum((slp - F32(0.14)) * F32(3.1), f0), f1)
            has_clf = cliff_t > F32(1e-3)
            if has_clf.any():
                cfi = np.flatnonzero(has_clf)
                alb[cfi] += (world.row_cliff[slot[cfi]] - alb[cfi]) * cliff_t[cfi, None]

            # Geological canyon sandstone strata bands along terraced mesa cliffs!
            if (terr > F32(0.08)).any():
                ti_s = np.flatnonzero(terr > F32(0.08))
                strata = f1 + F32(0.18) * np.sin(wy[ti_s] * F32(1.45)) * terr[ti_s] * np.minimum(cliff_t[ti_s] * F32(1.4) + F32(0.25), f1)
                alb[ti_s] *= strata[:, None]

            snow_t = np.minimum(np.maximum((wy - snow_h + brd * F32(3.0)) * F32(0.22), f0), f1) * (f1 - cliff_t * F32(0.55))
            has_snow = bool((snow_t > F32(1e-3)).any())
            if has_snow:
                sni = np.flatnonzero(snow_t > F32(1e-3))
                alb[sni] += (world.row_peak[slot[sni]] - alb[sni]) * snow_t[sni, None]

            # Wet darkened riverbank shoreline + micro-detail grain + climate tint
            shore = np.maximum(f1 - np.abs(wy - F32(WATER_LEVEL + 0.35)) * F32(1.1), f0)
            grain = (F32(0.95) + F32(0.20) * (det - F32(0.5)) * k_det) * (f1 - F32(0.30) * shore)
            alb *= grain[:, None]
            alb *= climate_tint[None, :]

            # Sun/moon directional + hemisphere lighting + localized Ark cast shadow
            ndl = np.maximum(nrm[:, 0] * sd0 + nrm[:, 1] * sd1 + nrm[:, 2] * sd2, f0)
            hemi = F32(0.5) * (nrm[:, 1] + f1)
            amb = amb_gnd + (amb_sky - amb_gnd) * hemi[:, None]

            adx = wx - F32(ark_x)
            adz = wz - F32(ark_z)
            # Only compute Ark elliptical ground shadow within bounding reach (~12% of pixels!)
            in_sh = (np.abs(adx) < F32(34.0)) & (np.abs(adz) < F32(44.0))
            if in_sh.any():
                si = np.flatnonzero(in_sh)
                alx = adx[si] * F32(cy_a) - adz[si] * F32(sy_a)
                alz = adx[si] * F32(sy_a) + adz[si] * F32(cy_a)
                sh_r2 = (alx * F32(1.0 / 13.5)) ** 2 + (alz * F32(1.0 / 22.0)) ** 2
                ndl[si] *= f1 - F32(0.48) * np.exp(-sh_r2 * F32(1.35))

            col = alb * (amb + scol * ndl[:, None])
            if flash > 0.01:
                col += alb * (flash * (F32(0.35) + F32(0.65) * nrm[:, 1]))[:, None] * np.array([0.65, 0.80, 1.00], F32)

            # Bioluminescent ground veins (distance LOD + sparse gather -> zero far speckle!)
            vein_lod = np.minimum(np.maximum(F32(1.25) - z_cam * F32(0.022), f0), f1)
            v_eff = vns * vein_lod + F32(0.05) * (f1 - vein_lod) * clr
            has_v = v_eff > F32(1e-3)
            if has_v.any():
                vi_g = np.flatnonzero(has_v)
                vpulse = np.maximum(vstr[vi_g], F32(look["vein_strength"] * 0.45)) * F32(0.55 + 0.55 * float(telem.pad_env) + 0.35 * float(telem.bass_env))
                col[vi_g] += (v_eff[vi_g] * vpulse)[:, None] * world.row_vein_col[slot[vi_g]]

            # Localized Ark Scanner 1 Ground Illumination + Rotating Target Reticle!
            tmats = np.full(len(t_idx), U8(MAT_TERRAIN), U8)
            if has_snow:
                tmats[snow_t > F32(0.55)] = U8(MAT_SNOW)

            sdx = wx - F32(s1x)
            sdz = wz - F32(s1z)
            r_cut1 = F32(scan_rad * 2.4)
            in_s1 = (np.abs(sdx) < r_cut1) & (np.abs(sdz) < r_cut1)
            if in_s1.any():
                s1i = np.flatnonzero(in_s1)
                dx1, dz1 = sdx[s1i], sdz[s1i]
                sd = np.sqrt(dx1 * dx1 + dz1 * dz1)
                sr = F32(scan_rad)
                pool = np.exp(-((sd * F32(1.0 / (scan_rad * 1.15))) ** 2))
                scan_boost = F32(0.64 + 0.25 * float(telem.energy) + 0.26 * self._hover_blend + 0.18 * float(telem.kick_env))
                col[s1i] += (alb[s1i] + F32(0.12)) * (pool * scan_boost * F32(0.72))[:, None] * look["scan_col"]

                ring_outer = np.exp(-(((sd - sr * F32(0.92)) * F32(1.20)) ** 2))
                sonar_r = sr * F32(0.18 + 0.78 * float(telem.beat_phase))
                ring_sonar = np.exp(-(((sd - sonar_r) * F32(1.40)) ** 2)) * F32(1.0 - 0.50 * float(telem.beat_phase))
                # Gently rotating crosshair reticle ticks!
                ct_r, st_r = F32(math.cos(t * 0.45)), F32(math.sin(t * 0.45))
                rx1 = dx1 * ct_r - dz1 * st_r
                rz1 = dx1 * st_r + dz1 * ct_r
                cross = (
                    ((np.abs(rx1) < F32(0.42)) | (np.abs(rz1) < F32(0.42)))
                    & (sd > sr * F32(0.32))
                    & (sd < sr * F32(1.08))
                ).astype(F32) * F32(0.54)
                # Center target lock beacon when scanning low!
                lock_dot = np.exp(-((sd * F32(0.62)) ** 2)) * F32(0.45 + 0.55 * self._hover_blend)
                rings = ring_outer * F32(0.94) + ring_sonar * F32(0.78) + cross + lock_dot * F32(0.50)
                col[s1i] += rings[:, None] * look["scan_ring_col"]
                tmats[s1i[(ring_outer > F32(0.42)) | (ring_sonar > F32(0.52))]] = U8(MAT_GLOW)

            # Localized Lidar Spot 2
            dx2 = wx - F32(s2x)
            dz2 = wz - F32(s2z)
            in_s2 = (np.abs(dx2) < F32(8.5)) & (np.abs(dz2) < F32(8.5))
            if in_s2.any():
                s2i = np.flatnonzero(in_s2)
                sd2_sq = dx2[s2i] * dx2[s2i] + dz2[s2i] * dz2[s2i]
                spot2 = np.exp(-sd2_sq * F32(0.09)) * F32(0.70 + 0.45 * float(telem.lead_env))
                col[s2i] += spot2[:, None] * look["scan_ring_col"]

            # Localized Ark Hydroponics Dome bounce glow on terrain below!
            in_b = (np.abs(adx) < F32(42.0)) & (np.abs(adz) < F32(42.0))
            if in_b.any():
                bi = np.flatnonzero(in_b)
                ark_ground_d2 = adx[bi] * adx[bi] + adz[bi] * adz[bi] + F32((ark_y - 6.0) ** 2)
                bounce = (F32(115.0) / (ark_ground_d2 + F32(135.0))) * F32(0.46 + 0.35 * float(telem.sub_env))
                col[bi] += alb[bi] * bounce[:, None] * look["dome_tint"]

            rgb_flat[t_idx] = col
            z_flat[t_idx] = z_cam
            mat_flat[t_idx] = tmats

        # ---- 2. SHADE SHIMMERING RIVERS & SERENE MIRROR LAKES ----
        w_idx = hit["water_idx"]
        if len(w_idx):
            wx = hit["water_wx"]
            wz = hit["water_wz"]
            w_dep = hit["water_depth"]
            z_cam = hit["water_t"] * cos_fwd[w_idx]

            rip_amp = F32(0.60 if ws["biome_name"] == "mirror_lakes" else (1.28 if squall > 0.35 else 1.0))
            ft = F32(t)
            w1 = np.sin(wx * F32(0.85) + wz * F32(0.62) + ft * F32(2.1))
            w2 = np.cos(wz * F32(1.45) - wx * F32(0.95) + ft * F32(2.8))
            w3 = np.sin(wx * F32(2.3) - wz * F32(1.9) + ft * F32(3.9))
            nx = (F32(0.055) * w1 - F32(0.038) * w2 + F32(0.024) * w3) * rip_amp
            nz = (F32(0.044) * w1 + F32(0.052) * w2 - F32(0.018) * w3) * rip_amp

            vx, vy, vz = rfx[w_idx], rfy[w_idx], rfz[w_idx]
            vn = vx * nx + vy + vz * nz
            rx_r = vx - F32(2.0) * vn * nx
            ry_r = np.abs(vy - F32(2.0) * vn)
            rz_r = vz - F32(2.0) * vn * nz

            k_hz = np.exp(-np.clip(ry_r, F32(0.0), F32(1.0)) * F32(4.6))
            hz_c = np.clip(look["horizon"] * ws["horizon_tint"] * F32(1.0 - 0.30 * squall), F32(0.0), F32(1.1))
            refl = look["mid_sky"] + (hz_c - look["mid_sky"]) * k_hz[:, None]
            if ws["aurora"] > 0.1:
                aw = F32(0.5) + F32(0.5) * np.sin(wx * F32(0.08) + ft * F32(0.9))
                refl = refl + (aw * F32(0.38 * ws["aurora"]))[:, None] * np.array([0.16, 0.92, 0.68], F32)
            if flash > 0.01:
                refl = refl + flash * np.array([0.55, 0.72, 0.95], F32)

            c_sun = rx_r * sd0 + ry_r * sd1 + rz_r * sd2
            cs_n = np.minimum(c_sun - F32(1.0), F32(0.0))
            glint = np.exp(cs_n * F32(160.0)) * F32(1.30) + np.exp(cs_n * F32(22.0)) * F32(0.24)

            adx = wx - F32(ark_x)
            adz = wz - F32(ark_z)
            ark_refl = np.exp(-((adx * F32(0.065)) ** 2 + (adz * F32(0.045)) ** 2))
            sdw_sq = (wx - F32(s1x)) ** 2 + (wz - F32(s1z)) ** 2
            scan_refl = np.exp(-(sdw_sq * F32(1.0 / max(1.0, (scan_rad * 1.1) ** 2))))

            # Shallow translucent turquoise margin + delicate nearby shoreline shimmer (zero far speckle!)
            shallow = np.exp(-w_dep * F32(2.2))
            shallow_col = np.minimum(look["water_deep"] * F32(1.35) + look["scan_col"] * F32(0.22), F32(1.0))
            water_base = look["water_deep"] + (shallow_col - look["water_deep"]) * shallow[:, None]
            foam_dist = np.maximum(F32(1.0) - z_cam * F32(1.0 / 28.0), F32(0.0))
            foam = np.exp(-((w_dep - F32(0.10)) * F32(12.0)) ** 2) * (F32(0.55) + F32(0.45) * w2) * foam_dist

            v_cl = F32(1.0) + np.clip(vn, F32(-1.0), F32(0.0))
            v2 = v_cl * v_cl
            fres = np.clip(F32(0.26) + F32(0.74) * (v2 * v2), F32(0.22), F32(0.96)) * F32(
                min(0.95, look["water_refl"] + (0.14 if ws["biome_name"] == "mirror_lakes" else 0.0))
            )
            fres *= (F32(1.0) - shallow * F32(0.45))

            wcol = (water_base * (F32(1.0) - fres)[:, None]
                    + refl * fres[:, None]
                    + glint[:, None] * scol
                    + (foam * F32(0.32))[:, None] * (look["sun_col"] * F32(0.5) + F32(0.5))
                    + (ark_refl * F32(0.48))[:, None] * look["dome_tint"]
                    + (scan_refl * F32(0.88))[:, None] * look["scan_col"])

            rgb_flat[w_idx] = wcol
            z_flat[w_idx] = z_cam
            mat_flat[w_idx] = U8(MAT_WATER)

    # -- Space Ark 3D rendering --------------------------------------------
    def _render_ark(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, ws: dict,
                    scan1: np.ndarray, scan2: np.ndarray, scan_rad: float,
                    t: float, telem):
        """Render the Space Ark 3D mesh, botanical conservatory dome, Mach plumes & telemetry scanner."""
        mesh = self._mesh
        rot = ark_rotation_matrix(self._ark_yaw, self._ark_pitch, self._ark_roll)
        pos = self._ark_pos

        verts_w = transform_points(mesh.verts, pos, rot, 1.0)
        normals_w = (mesh.normals @ rot.T).astype(F32)

        pad = float(telem.pad_env)
        bass = float(telem.bass_env)
        sub = float(telem.sub_env)
        kick = float(telem.kick_env)
        snare = float(telem.snare_env)
        lead = float(telem.lead_env)
        energy = float(telem.energy)

        # Reuse preallocated mesh shading buffers (zero per-frame allocations!)
        cols = self._ark_cols
        em = self._ark_em
        cols[:] = mesh.colors
        em.fill(F32(0.0))

        # Conservatory Hydroponics Dome: rich emerald-viridian lower glazing + warm sunlit botanical crest!
        dome_gain = F32(0.34 + 0.18 * pad + 0.12 * bass + (0.10 if telem.is_drop else 0.0))
        dome_col = np.clip(cols[mesh.dome_mask] * F32(0.76) + look["dome_tint"] * F32(0.28), F32(0.0), F32(0.95))
        cols[mesh.dome_mask] = dome_col
        em[mesh.dome_mask] = dome_col * dome_gain
        # Warm sunlit golden-emerald core along the upper dome crest (depth instead of flat white-mint!)
        core_gain = F32(0.50 + 0.24 * pad + 0.16 * bass)
        em[mesh.dome_core_mask] = cols[mesh.dome_core_mask] * core_gain

        win_gain = F32(0.76 + 0.24 * energy)
        em[mesh.window_mask] = cols[mesh.window_mask] * win_gain

        cond_gain = F32(0.45 + 0.35 * bass + 0.25 * math.sin(t * 3.0))
        em[mesh.conduit_mask] = cols[mesh.conduit_mask] * cond_gain

        eng_gain = F32(0.92 + 0.55 * sub + 0.35 * kick + 0.48 * self._liftoff_boost)
        em[mesh.engine_mask] = cols[mesh.engine_mask] * eng_gain

        # Transform key Ark attachment points in ONE tiny batch
        key_local = np.array([
            [0.0, 7.2, 2.2],
            [float(mesh.scanner_origin[0]), float(mesh.scanner_origin[1]), float(mesh.scanner_origin[2])],
            [0.0, 0.0, -25.0],
        ], F32)
        key_w = transform_points(key_local, pos, rot)
        dome_world, scan_orig_w, stern_w = key_w[0], key_w[1], key_w[2]
        rim_fill_w = pos + (cam.pos - pos) * F32(0.45) + np.array([0.0, 12.0, 0.0], F32)
        ark_lights = (
            (dome_world, look["dome_tint"] * F32(0.48), 20.0),
            (scan_orig_w, look["scan_col"] * F32(0.54), 16.0),
            (stern_w, np.array([0.24, 0.80, 1.00], F32) * F32(0.48 + 0.30 * sub + 0.35 * self._liftoff_boost), 13.0),
            (rim_fill_w, look["sun_col"] * F32(0.22) + np.array([0.14, 0.22, 0.34], F32), 42.0),
        )

        flash_amb = look["amb_sky"] + F32(self._lightning * 0.42) * np.array([0.60, 0.78, 1.00], F32)
        rasterize_triangles(
            fb,
            cam,
            verts_w,
            mesh.tris,
            cols,
            normals=normals_w,
            mat_ids=mesh.mat_ids,
            light_dir=look["sun_dir"],
            light_col=look["sun_col"] * F32(max(0.55, min(0.95, look["sun_strength"] * 0.88))),
            amb_sky=np.maximum(flash_amb * F32(1.45), np.array([0.20, 0.26, 0.38], F32)),
            amb_gnd=np.maximum(look["amb_gnd"] * F32(1.35), np.array([0.10, 0.14, 0.22], F32)) + look["scan_col"] * F32(0.14),
            point_lights=ark_lights,
            fog_col=ws["mist_col"],
            fog_dist=look["fog_dist"] * 1.45,
            cull_back=True,
            emissive=em,
            spec_strength=0.34,
            spec_power=26.0,
        )

        stamper = fb.get_stamper()

        # Batch ALL Ark glow elements (portholes, nav beacons, telemetry scan rings) into ONE soft_splat!
        glow_pts = [transform_points(mesh.portholes[:, :3], pos, rot)]
        glow_rad = [mesh.portholes[:, 3]]
        glow_col = [mesh.porthole_cols * F32(0.84 + 0.22 * pad)]
        glow_zoff = [np.full(len(mesh.portholes), F32(0.35), F32)]
        glow_rmax = [np.full(len(mesh.portholes), F32(2.0), F32)]

        # Blinking navigation beacons
        b_w = transform_points(mesh.beacon_pts, pos, rot)
        sn_b = np.maximum(np.sin(F32(t * 2.8) + mesh.beacon_phases), F32(0.0))
        sn2 = sn_b * sn_b
        blink = F32(0.35 + 0.25 * kick) + F32(0.88) * (sn2 * sn2)
        glow_pts.append(b_w)
        glow_rad.append(np.full(len(b_w), F32(0.85), F32))
        glow_col.append(mesh.beacon_cols * blink[:, None])
        glow_zoff.append(np.full(len(b_w), F32(0.50), F32))
        glow_rmax.append(np.full(len(b_w), F32(3.8), F32))

        # 3 animated glowing holographic telemetry scan-rings descending down the main scanner cone!
        ring_n = 10
        ang_r = np.arange(ring_n, dtype=F32) * F32(math.tau / ring_n)
        cone_vec = scan1 - scan_orig_w
        ring_base_col = look["scan_ring_col"] * F32(0.58) + look["scan_col"] * F32(0.42)
        for rk in range(3):
            u_r = ((rk / 3.0) + t * 0.52) % 1.0
            c_r = scan_orig_w + cone_vec * F32(u_r)
            rad_r = F32(1.45 + (scan_rad * 0.90 - 1.45) * u_r)
            a_spin = ang_r + F32(t * (0.9 if rk % 2 == 0 else -0.7))
            pts_r = np.stack((
                c_r[0] + np.cos(a_spin) * rad_r,
                np.full(ring_n, c_r[1], F32),
                c_r[2] + np.sin(a_spin) * rad_r,
            ), axis=1)
            fade_r = F32(math.sin(u_r * math.pi) * (0.55 + 0.35 * self._hover_blend + 0.20 * kick))
            glow_pts.append(pts_r)
            glow_rad.append(np.full(ring_n, F32(0.42 + 0.22 * u_r), F32))
            glow_col.append(np.broadcast_to(ring_base_col * fade_r, (ring_n, 3)))
            glow_zoff.append(np.zeros(ring_n, F32))
            glow_rmax.append(np.full(ring_n, F32(1.85), F32))

        gp_all = np.concatenate(glow_pts, axis=0)
        gr_all = np.concatenate(glow_rad, axis=0)
        gc_all = np.concatenate(glow_col, axis=0)
        gz_all = np.concatenate(glow_zoff, axis=0)
        gm_all = np.concatenate(glow_rmax, axis=0)
        gsx, gsy, gdep, gval = cam.project(gp_all)
        if gval.any():
            gi = np.flatnonzero(gval)
            grp = np.minimum(np.maximum(cam.pixel_radius(gr_all[gi], gdep[gi]), F32(0.50)), gm_all[gi])
            stamper.soft_splat(
                fb, gsx[gi], gsy[gi], gdep[gi] - gz_all[gi], grp, gc_all[gi],
                additive=True, mat_id=MAT_GLOW, depth_test=True,
            )

        # Rear main drive plasma plumes: 6 crisp outer cones + batched Mach shock-diamonds & cores!
        aft_dir = (np.array([0.0, 0.0, -1.0], F32) @ rot.T)
        throttle = 0.65 + 0.35 * (1.0 - self._hover_blend) + 0.55 * self._liftoff_boost
        plume_len = (6.0 + 4.4 * sub + 3.2 * kick + (2.0 if telem.is_drop else 0.0)) * throttle
        plume_int = (0.40 + 0.24 * sub + 0.18 * kick) * min(1.35, throttle)
        rt_w = transform_points(mesh.rear_thrusters[:, :3], pos, rot)
        plume_outer_col = np.array([0.14, 0.66, 1.00], F32)
        plume_core_col = np.array([0.62, 0.96, 1.00], F32)

        for i in range(len(rt_w)):
            o = rt_w[i]
            r0 = float(mesh.rear_thrusters[i, 3])
            tip = o + aft_dir * F32(plume_len * (0.96 if i < 4 else 0.68))
            draw_volumetric_beam_3d(
                fb, cam, o, tip, r0 * 0.90, r0 * 0.14,
                plume_outer_col, intensity=plume_int, mat_id=MAT_FLAME, depth_fade=True,
            )

        # Batched nozzle cores + animated Mach shock-diamonds + ventral hover plumes + ground mist!
        splat_pts = [rt_w]
        splat_rad = [mesh.rear_thrusters[:, 3] * F32(1.05)]
        core_gain = F32((0.68 + 0.36 * kick + 0.26 * sub) * min(1.32, throttle))
        splat_col = [np.broadcast_to(plume_core_col * core_gain, (len(rt_w), 3))]

        for m_k in range(3):
            u_m = ((m_k / 3.0) + t * 3.2) % 1.0
            d_m = F32(plume_len * (0.14 + 0.66 * u_m))
            m_pos = rt_w[:4] + aft_dir[None, :] * d_m
            m_rad = mesh.rear_thrusters[:4, 3] * F32(0.72 * (1.0 - 0.55 * u_m))
            m_fade = F32((1.0 - u_m) * (0.72 + 0.35 * kick + 0.25 * sub) * min(1.25, throttle))
            splat_pts.append(m_pos)
            splat_rad.append(m_rad)
            splat_col.append(np.broadcast_to(plume_core_col * m_fade, (4, 3)))

        # Ventral hover-descent thrusters rendered as pulsing stacked plasma jet rings (zero extra beam passes!)
        hover_gain = 0.24 + 0.58 * self._hover_blend + 0.44 * self._liftoff_boost + 0.24 * sub + 0.20 * kick
        down_dir = (np.array([0.0, -1.0, 0.0], F32) @ rot.T)
        ht_w = transform_points(mesh.hover_thrusters[:, :3], pos, rot)
        h_len = 2.6 + 3.8 * self._hover_blend + 2.8 * self._liftoff_boost + 1.6 * kick
        h_col = np.array([0.24, 0.88, 1.00], F32)
        n_hj = 4 if (self._hover_blend > 0.18 or self._liftoff_boost > 0.12) else 2
        for hk in range(n_hj):
            u_h = (hk / float(n_hj) + t * 3.6) % 1.0 if hk > 0 else 0.0
            h_pos = ht_w + down_dir[None, :] * F32(h_len * u_h)
            h_rad = mesh.hover_thrusters[:, 3] * F32(0.90 * (1.0 - 0.55 * u_h))
            h_fade = F32((1.0 - 0.72 * u_h) * hover_gain * (0.80 if hk == 0 else 0.62))
            splat_pts.append(h_pos)
            splat_rad.append(h_rad)
            splat_col.append(np.broadcast_to(h_col * h_fade, (len(ht_w), 3)))

        # Swirling luminescent ground-effect mist wisps under the Ark during low approach/scan!
        if self._hover_blend > 0.22:
            n_v = 10
            va = np.arange(n_v, dtype=F32) * F32(math.tau / n_v) + F32(t * 2.1)
            vr = F32(5.5 + 4.5 * ((t * 0.55) % 1.0)) + F32(1.4) * np.sin(va * F32(2.0))
            vx = F32(pos[0]) + np.cos(va) * vr
            vz = F32(pos[2]) + np.sin(va) * vr
            vy = np.full(n_v, F32(max(WATER_LEVEL + 0.3, float(scan1[1]) + 0.55)), F32)
            splat_pts.append(np.stack((vx, vy, vz), axis=1))
            splat_rad.append(np.full(n_v, F32(1.15), F32))
            v_col = (ws["mist_col"] * F32(0.45) + look["scan_col"] * F32(0.55)) * F32(0.28 * self._hover_blend)
            splat_col.append(np.broadcast_to(v_col, (n_v, 3)))

        all_sp = np.concatenate(splat_pts, axis=0)
        all_sr = np.concatenate(splat_rad, axis=0)
        all_sc = np.concatenate(splat_col, axis=0)
        tsx, tsy, td, tval = cam.project(all_sp)
        if tval.any():
            ti = np.flatnonzero(tval)
            trp = np.minimum(np.maximum(cam.pixel_radius(all_sr[ti], td[ti]), F32(0.8)), F32(4.4))
            stamper.soft_splat(
                fb, tsx[ti], tsy[ti], td[ti] - F32(0.40), trp, all_sc[ti],
                additive=True, mat_id=MAT_FLAME, depth_test=True,
            )

        # Sweeping Volumetric Landing-Site Scanner Cones
        beam_int = 0.36 + 0.20 * self._hover_blend + 0.08 * pad + 0.06 * kick
        if ws["precip"] == "rain" or ws["squall"] > 0.35:
            beam_int *= 1.38
        elif ws["stars"] > 0.65:
            beam_int *= 1.24

        draw_volumetric_beam_3d(
            fb, cam, scan_orig_w, scan1,
            r_start=1.55, r_end=scan_rad * 0.94,
            color=look["scan_col"], intensity=beam_int,
            mat_id=MAT_GLOW, depth_fade=True,
        )
        draw_volumetric_beam_3d(
            fb, cam, scan_orig_w, scan1,
            r_start=0.48, r_end=scan_rad * 0.28,
            color=look["scan_ring_col"] * F32(0.48) + look["scan_col"] * F32(0.52),
            intensity=beam_int * 0.48,
            mat_id=MAT_GLOW, depth_fade=True,
        )
        lidar_int = 0.22 + 0.20 * lead + 0.18 * snare
        draw_volumetric_beam_3d(
            fb, cam, scan_orig_w, scan2,
            r_start=0.35, r_end=2.4,
            color=look["scan_ring_col"], intensity=lidar_int,
            mat_id=MAT_GLOW, depth_fade=True,
        )

    # -- dancing flora, ground creatures, and sky-glider flock -------------
    def _render_living_world(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, ws: dict,
                             scan1: np.ndarray, scan_rad: float, t: float, telem):
        """Stamp Z-buffered frustum-culled streamed dancing trees, meadow creatures & sky gliders."""
        stamper = fb.get_stamper()
        pal = look["flora_palette"]
        excite = self._hover_blend
        half_tan_x = (float(cam.W) / max(1.0, 2.0 * float(cam.f))) * 1.18

        parts = []
        flora = gather_dancing_flora(self._world, cam.pos, cam.fwd, pal, t, telem,
                                     scan_excite=excite, max_dist=112.0,
                                     cam_right=cam.right, half_tan_x=half_tan_x)
        if flora is not None:
            parts.append(flora)
        crits = gather_dancing_creatures(self._world, cam.pos, cam.fwd, self._ark_pos, pal, t, telem,
                                         scan_excite=excite, max_dist=100.0,
                                         cam_right=cam.right, half_tan_x=half_tan_x)
        if crits is not None:
            parts.append(crits)
        gliders = gather_sky_gliders(self._ark_pos, t, telem, look["glider_body"], look["glider_tip"])
        if gliders is not None:
            parts.append(gliders)

        if not parts:
            return

        wx = np.concatenate([p[0] for p in parts])
        wy = np.concatenate([p[1] for p in parts])
        wz = np.concatenate([p[2] for p in parts])
        rad = np.concatenate([p[3] for p in parts])
        col = np.concatenate([p[4] for p in parts])
        mat = np.concatenate([p[5] for p in parts])

        pts = np.stack((wx, wy, wz), axis=1)
        sx, sy, depth, valid = cam.project(pts)
        if not valid.any():
            return
        vi = np.flatnonzero(valid)
        sx, sy, depth = sx[vi], sy[vi], depth[vi]
        rad, col, mat = rad[vi], col[vi], mat[vi]
        wx, wy, wz = wx[vi], wy[vi], wz[vi]

        is_glow = (mat == U8(MAT_GLOW))
        amb_lvl = float(look["amb_sky"].mean() + look["sun_strength"] * 0.42 * (1.0 - 0.35 * ws["squall"]) + self._lightning * 0.45)
        lit_gain = F32(max(0.56, min(1.22, amb_lvl + 0.34)))
        col = np.where(is_glow[:, None], col * F32(1.16), col * lit_gain)

        sd2 = (wx - F32(scan1[0])) ** 2 + (wz - F32(scan1[2])) ** 2
        in_beam = np.exp(-sd2 * F32(1.0 / max(1.0, (scan_rad * 1.15) ** 2)))
        col = col + (in_beam * F32(0.34))[:, None] * look["scan_col"]

        rp = np.clip(cam.pixel_radius(rad, depth), F32(0.55), F32(14.5))
        stamper.stamp_discs(fb, sx, sy, depth, rp, col, mat_id=mat, alpha=1.0, additive=False, dome=0.28)

    # -- evolving 3D procedural weather particles --------------------------
    def _render_weather(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, ws: dict, t: float, telem):
        """Render procedurally evolving 3D weather (rain squalls, snowflakes, golden/biolum spores)."""
        precip = ws["precip"]
        squall = float(ws["squall"])
        stamper = fb.get_stamper()
        snare = float(telem.snare_env)
        hat = float(telem.hat_env)
        pad = float(telem.pad_env)

        box_xy = F32(34.0)
        box_y = F32(22.0)
        anchor = cam.pos + cam.fwd * F32(16.0)
        base = self._sky.part_pos
        ph = self._sky.part_ph
        spd = self._sky.part_speed

        if precip == "rain":
            n_rain = int(42 + 48 * min(1.0, squall + 0.3))
            u = (base[:n_rain, 0] + F32(t * (0.28 + 0.16 * squall)) * spd[:n_rain]) % F32(1.0)
            v = (base[:n_rain, 1] - F32(t * 1.65) * spd[:n_rain]) % F32(1.0)
            w = (base[:n_rain, 2] + F32(t * 0.12) * spd[:n_rain]) % F32(1.0)
            p0 = np.stack((
                anchor[0] + (u - F32(0.5)) * box_xy,
                anchor[1] + (v - F32(0.5)) * box_y,
                anchor[2] + (w - F32(0.5)) * box_xy,
            ), axis=1)
            streak = np.array([0.48, -1.65, 0.14], F32)
            p1 = p0 + streak[None, :]
            rain_col = np.array([0.52, 0.72, 0.88], F32) * F32(0.38 + 0.35 * squall + 0.50 * self._lightning)
            draw_line_3d(fb, cam, p0, p1, rain_col, width_px=0.85, mat_id=MAT_SKY,
                         additive=True, alpha=0.45, glow=0.0)
            if self._lightning > 0.38:
                self._draw_lightning_bolt(fb, cam)
        elif precip == "snow":
            u = (base[:, 0] + F32(t * 0.08) * spd + F32(0.03) * np.sin(F32(t * 1.6) + ph)) % F32(1.0)
            v = (base[:, 1] - F32(t * 0.22) * spd) % F32(1.0)
            w = (base[:, 2] + F32(t * 0.06) * spd + F32(0.03) * np.cos(F32(t * 1.3) + ph)) % F32(1.0)
            pts = np.stack((
                anchor[0] + (u - F32(0.5)) * box_xy,
                anchor[1] + (v - F32(0.5)) * box_y,
                anchor[2] + (w - F32(0.5)) * box_xy,
            ), axis=1)
            sx, sy, depth, valid = cam.project(pts)
            if valid.any():
                vi = np.flatnonzero(valid)
                rp = np.clip(cam.pixel_radius(F32(0.18), depth[vi]), F32(0.55), F32(1.65))
                scol = np.array([0.86, 0.96, 1.00], F32) * F32(0.62 + 0.25 * hat)
                stamper.soft_splat(fb, sx[vi], sy[vi], depth[vi], rp, scol,
                                   additive=True, mat_id=MAT_STAR, depth_test=True)
        else:
            swirl = F32(0.045 + 0.035 * snare + 0.025 * hat)
            u = (base[:, 0] + F32(t * 0.055) * spd + swirl * np.sin(F32(t * 1.8) + ph)) % F32(1.0)
            v = (base[:, 1] + F32(t * (0.075 + 0.05 * snare)) * spd) % F32(1.0)
            w = (base[:, 2] + F32(t * 0.045) * spd + swirl * np.cos(F32(t * 1.5) + ph)) % F32(1.0)
            pts = np.stack((
                anchor[0] + (u - F32(0.5)) * box_xy,
                anchor[1] + (v - F32(0.5)) * box_y,
                anchor[2] + (w - F32(0.5)) * box_xy,
            ), axis=1)
            sx, sy, depth, valid = cam.project(pts)
            if valid.any():
                vi = np.flatnonzero(valid)
                tw = F32(0.55) + F32(0.45) * np.sin(F32(t * 4.5) + ph[vi])
                rp = np.clip(cam.pixel_radius(F32(0.24), depth[vi]), F32(0.65), F32(2.2))
                b_pal = BIOMES[ws["biome_name"]]["flora_pal"]
                c_a = b_pal[4]
                c_b = look["scan_col"]
                mix = ((vi & 1) == 0).astype(F32)[:, None]
                pcol = (c_a * mix + c_b * (F32(1.0) - mix)) * (tw * F32(0.75 + 0.55 * pad + 0.45 * snare))[:, None]
                stamper.soft_splat(fb, sx[vi], sy[vi], depth[vi], rp, pcol,
                                   additive=True, mat_id=MAT_GLOW, depth_test=True)

    def _draw_lightning_bolt(self, fb: FrameBuffer3D, cam: Camera3D):
        """Render a crisp forked lightning bolt descending from storm clouds."""
        s = self._bolt_seed
        side = -1.0 if (s % 2 == 0) else 1.0
        bx = float(cam.pos[0]) + float(cam.fwd[0]) * 118.0 + float(cam.right[0]) * (side * (26.0 + (s % 3) * 12.0))
        bz = float(cam.pos[2]) + float(cam.fwd[2]) * 118.0 + float(cam.right[2]) * (side * (26.0 + (s % 3) * 12.0))
        by_top = float(cam.pos[1]) + 46.0
        by_bot = max(WATER_LEVEL, sample_height(self._world, bx, bz))
        segs_a, segs_b = [], []
        px, py, pz = bx, by_top, bz
        n_seg = 6
        for k in range(1, n_seg + 1):
            frac = k / n_seg
            nx = bx + math.sin(s * 3.7 + k * 2.4) * 5.2 * (1.0 - 0.5 * frac)
            ny = by_top + (by_bot - by_top) * frac
            nz = bz + math.cos(s * 2.9 + k * 1.9) * 3.0
            segs_a.append((px, py, pz))
            segs_b.append((nx, ny, nz))
            if k == 2:
                segs_a.append((nx, ny, nz))
                segs_b.append((nx + side * 8.5, ny - 11.0, nz + 2.0))
            px, py, pz = nx, ny, nz
        bcol = np.array([0.78, 0.90, 1.00], F32) * F32(self._lightning * 1.25)
        draw_line_3d(fb, cam, np.asarray(segs_a, F32), np.asarray(segs_b, F32),
                     bcol, width_px=1.35, mat_id=MAT_GLOW, additive=True, alpha=0.95, glow=1.1)

    # -- main render pipeline ----------------------------------------------
    def render(self, cv, mode="ascii", telem=None):
        if telem is None:
            from ..telemetry import Telemetry
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        H, W = max(2, cv.h * 2), max(1, cv.w)
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        fb = self._fb
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        look = self._current_look()
        t = self.t
        self._world.ensure_streamed(self._flight_z)
        ws = self._compute_weather_state(look, t)

        # 1. Compute Space Ark pose & procedurally directed camera
        self._compute_ark_pose(t, telem)
        cam = self._build_camera(H, W, t, telem)

        if self._shot_id != self._last_shot_id or mode != self._last_mode:
            self._held = None
            self._last_shot_id = self._shot_id
            self._last_mode = mode

        # Sweeping landing-site scanner targets (locks tightly onto clearing during approach/descend_scan!)
        ax, ay, az = float(self._ark_pos[0]), float(self._ark_pos[1]), float(self._ark_pos[2])
        cl_x, cl_z, _cr = self._target_clearing
        sweep_x = ax + 8.5 * math.sin(t * 0.72)
        sweep_z = az + 7.5 + 5.5 * math.cos(t * 0.54)
        lock = 0.78 * self._hover_blend * math.exp(-((az - cl_z) / 38.0) ** 2)
        s1x = sweep_x * (1.0 - lock) + (cl_x + 2.8 * math.sin(t * 1.15)) * lock
        s1z = sweep_z * (1.0 - lock) + (cl_z + 2.4 * math.cos(t * 0.92)) * lock
        s1y = max(WATER_LEVEL, sample_height(self._world, s1x, s1z))
        scan1 = np.array([s1x, s1y, s1z], F32)
        scan_rad = 8.4 + 2.0 * math.sin(t * 1.4) + 1.4 * float(telem.kick_env)

        s2x = ax + 12.0 * math.cos(t * 1.25 + 0.9)
        s2z = az + 12.0 + 7.5 * math.sin(t * 0.95)
        s2y = max(WATER_LEVEL, sample_height(self._world, s2x, s2z))
        scan2 = np.array([s2x, s2y, s2z], F32)

        # 2. Endless Streamed 3D Biome Terrain + Shimmering Rivers / Mirror Lakes FIRST
        rx, ry, rz = cam.ray_dirs()
        self._render_terrain_and_water(fb, cam, rx, ry, rz, look, ws, scan1, scan2, scan_rad, t, telem)

        # 3. Masked Atmospheric Exoplanet Sky + Horizon Mountain Silhouettes (only shades visible sky pixels!)
        sky_mask = fb.zbuf >= F32(1e5)
        self._sky.draw(fb.rgb, fb.matbuf, cam, rx, ry, rz, t, telem, look,
                       lightning_flash=self._lightning, weather_state=ws, sky_mask=sky_mask)

        # 4. Z-Buffered Streamed Dancing Flora, Hopping Meadow Creatures & Soaring Sky Gliders
        self._render_living_world(fb, cam, look, ws, scan1, scan_rad, t, telem)

        # 5. Hero 3D StasisKit Space Ark, Glowing Hydroponics Dome, Thrusters & Scanner Cones
        self._render_ark(fb, cam, look, ws, scan1, scan2, scan_rad, t, telem)

        # 6. Dynamic Evolving 3D Weather Particles & Storm Lightning
        self._render_weather(fb, cam, look, ws, t, telem)

        # 7. StasisKit Post-Processing
        rgb = apply_height_fog(
            fb.rgb, fb.zbuf, cam, ws["mist_col"],
            density=ws["mist_density"], height_falloff=0.12,
            far_dist=look["fog_dist"], skip_sky=True,
        )
        rgb = add_bloom(rgb, threshold=0.66, strength=0.34, radius=2)
        rgb = tonemap_soft(rgb, exposure=1.05)
        rgb = apply_vignette(rgb, strength=0.17)
        fb.rgb[:] = rgb

        # 8. Semantic StasisKit-grade ASCII & Half-Block Blit
        self._held = blit_semantic(
            cv, fb, mode=mode, held=self._held,
            edge_strength=0.38, gamma=0.92, floor=0.055, bgfill=0.30,
        )
