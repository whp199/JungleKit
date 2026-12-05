# SPDX-License-Identifier: AGPL-3.0-or-later
"""LLM-tan Live Jam — StasisKit-grade 3D live concert scene featuring all 7 LLM-tans!

Gemma-chan, Neon-chan, Kimi-chan, Dipsy, Inky, Mini-chan, and Chonk jam together live
on a tiered 3D concert stage playing real audio-synced 3D instruments:
  - Chonk      (center-back drum riser): Full 3D Drum Kit (kick flex, snare, toms, wobbling cymbals)
  - Dipsy      (mid-left wing):          Open-Lid 3D Concert Grand Piano (golden harp & rippling keys)
  - Neon-chan  (mid-right synth riser):  Glowing Dual-Tier 3D Synthesizer & Holographic Wave Station
  - Mini-chan  (front-left):             Sleek Black/White/Teal Electric Lead Guitar
  - Gemma-chan (front-center star!):     Luminous Cyan/Pink Lead Keytar & Stage Mic (+ drop hype point!)
  - Kimi-chan  (front-right):            Monochrome White-Piped Electric Bass Guitar
  - Inky       (stage-right wing riser): Luminous Violet Electric Violin + Rippling Glossy Ink Puddle

Driven by a seeded non-repeating procedural multi-camera concert director across 5 angles
and 3 live concert venues ("Velvet Jazz Club", "Starlight Rooftop Live", "Prism Arena Live").
"""

from __future__ import annotations

import math

import numpy as np

from ..telemetry import Telemetry
from ..util import Drift, clamp
from ._characters import (
    draw_chonk_3d,
    draw_dipsy_3d,
    draw_gemma_3d,
    draw_inky_3d,
    draw_kimi_3d,
    draw_mini_3d,
    draw_neon_3d,
)
from ._gfx3d import (
    F32,
    MAT_GLOW,
    MAT_WOOD,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_vignette,
    blit_semantic,
    draw_line_3d,
    hex_rgb,
    normalize3,
    tonemap_soft,
)
from .band_props import (
    LOOKS,
    PIANO_ORIGIN,
    STAGE_SLOTS,
    SYNTH_ORIGIN,
    BandDrumKit3D,
    HandheldInstruments3D,
    PianoAndSynthFX3D,
    draw_concert_stage,
    draw_floating_music_notes,
    draw_stage_spotlights,
    render_venue_backdrop,
    rot_y,
)
from .base import Scene


def _safe_f(val, default: float = 0.0, lo: float = -1e6, hi: float = 1e6) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return lo if x < lo else (hi if x > hi else x)


class BandScene(Scene):
    """3D live concert jam featuring all 7 LLM-tans playing real audio-synced instruments."""

    key = "band"
    title = "LLM-tan Live Jam"
    subtitle = "Gemma, Neon, Kimi, Dipsy, Inky, Mini & Chonk live band"
    default_genre = "liquid"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.30
    gamma = 0.90
    floor = 0.052
    edges = False
    variants = ("jazz_lounge", "rooftop_twilight", "festival_dome")
    variant_labels = (
        "Velvet Jazz Club",
        "Starlight Rooftop Live",
        "Prism Arena Live",
    )

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        if self.rng is None:
            self.rng = np.random.default_rng(777)
        rng = self.rng

        self._fb: FrameBuffer3D | None = None
        self._held = None
        self._cam = Camera3D(pos=(0.0, 2.52, 6.95), target=(0.0, 1.38, -0.35), fov_deg=50.5, W=140, H=88)

        # Precomputed fast batched 3D instrument rigs
        self._kit = BandDrumKit3D()
        self._keys_fx = PianoAndSynthFX3D()
        self._handheld = HandheldInstruments3D()

        # Organic non-repeating camera & motion drifts
        self._drift_x = Drift(period=8.4, seed=int(rng.integers(1 << 30)))
        self._drift_y = Drift(period=10.2, seed=int(rng.integers(1 << 30)))
        self._drift_z = Drift(period=12.6, seed=int(rng.integers(1 << 30)))

        # Smoothed audio stem envelopes
        self._kick_s = 0.0
        self._snare_s = 0.0
        self._hat_s = 0.0
        self._break_s = 0.0
        self._bass_s = 0.0
        self._sub_s = 0.0
        self._lead_s = 0.0
        self._pad_s = 0.35
        self._fx_s = 0.15
        self._energy_s = 0.45
        self._last_kick_hits = -1
        self._last_snare_hits = -1
        self._last_bar = -1
        self._last_track = -1
        self._last_section = ""
        self._was_drop = False
        self._was_breakdown = False
        self._drum_alt = 0

        # Procedural Multi-Camera Live Concert Director State
        # Opens on Wide Full-Band Hero (0), then glides organically across all 5 camera families!
        self._shot_idx = 0
        self._shot_t = 0.0
        self._shot_dur = 9.5
        self._shot_bars_left = 7
        self._shot_side = 1.0
        self._shot_dir = 1.0
        self._shot_fov_off = 0.0
        self._shot_roll = 0.0
        self._cam_cut_pending = False
        self._cam_shake = 0.0
        self._shot_history: list[int] = [0]

        # Per-musician live expression & hype choreography timers
        self._blink_t = np.array([2.4, 3.1, 1.8, 2.9, 3.7, 2.1, 3.4], F32)
        self._gemma_hype_t = 0.0

        # Floating glowing 3D musical notes pool (20 notes max)
        self._n_notes = 20
        self._note_pos = np.zeros((self._n_notes, 3), F32)
        self._note_vel = np.zeros((self._n_notes, 3), F32)
        self._note_life = np.zeros(self._n_notes, F32)
        self._note_max = np.ones(self._n_notes, F32)
        self._note_col = np.ones((self._n_notes, 3), F32)
        self._note_cursor = 0
        self._note_cd = 0.0

        # Celebratory Prism Arena drop confetti pool (52 pieces max -> <3 KB RAM!)
        self._n_conf = 52
        self._conf_pos = np.zeros((self._n_conf, 3), F32)
        self._conf_vel = np.zeros((self._n_conf, 3), F32)
        self._conf_life = np.zeros(self._n_conf, F32)
        self._conf_max = np.ones(self._n_conf, F32)
        self._conf_col = np.ones((self._n_conf, 3), F32)
        self._conf_ph = rng.uniform(0.0, math.tau, self._n_conf).astype(F32)

        # Ambient warm concert light-dust motes (32 subtle sparkles)
        self._mote_base = np.column_stack(
            (
                rng.uniform(-4.4, 4.4, 32),
                rng.uniform(0.8, 3.9, 32),
                rng.uniform(-2.6, 2.6, 32),
            )
        ).astype(F32)
        self._mote_ph = rng.uniform(0.0, math.tau, 32).astype(F32)
        self._mote_ci = rng.integers(0, 3, 32)

    # ------------------------------------------------------------------ lifecycle
    def _look_key(self) -> str:
        return self.variants[self.variant % len(self.variants)]

    def resize(self, w: int, h: int) -> None:
        self._held = None
        if self._fb is not None:
            self._fb.resize(max(2, h * 2), max(1, w))

    def on_variant(self) -> None:
        self._held = None
        self._cam_cut_pending = True

    def on_enter(self) -> None:
        self._held = None
        if float(self._note_life.max()) <= 0.0:
            self._spawn_note("dipsy", 0.85)
            self._spawn_note("inky", 0.90)
            self._spawn_note("gemma", 0.80)
            self._spawn_note("neon", 0.78)

    def on_exit(self) -> None:
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._held = None

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 32 or self.h < 14:
            return None
        return (int(self.w * 0.14), int(self.h * 0.16), max(12, int(self.w * 0.72)), max(6, int(self.h * 0.56)))

    # ------------------------------------------------------------------ particles
    def _spawn_note(self, who: str, strength: float = 1.0) -> None:
        rng = self.rng
        idx = self._note_cursor % self._n_notes
        self._note_cursor += 1

        if who == "inky":
            origin = STAGE_SLOTS["inky"][0] + np.array([rng.uniform(-0.25, 0.25), rng.uniform(0.50, 1.35), rng.uniform(-0.18, 0.18)], F32)
            col = hex_rgb("#b870ff")
        elif who == "dipsy":
            origin = PIANO_ORIGIN + np.array([rng.uniform(-0.35, 0.45), rng.uniform(1.05, 1.45), rng.uniform(-0.25, 0.25)], F32)
            col = hex_rgb("#ffd85c") if rng.random() < 0.55 else hex_rgb("#4892ff")
        elif who == "neon":
            origin = SYNTH_ORIGIN + np.array([rng.uniform(-0.35, 0.45), rng.uniform(1.10, 1.55), rng.uniform(-0.18, 0.18)], F32)
            col = hex_rgb("#28ecff") if rng.random() < 0.5 else hex_rgb("#ff4ed0")
        elif who == "mini":
            origin = STAGE_SLOTS["mini"][0] + np.array([rng.uniform(-0.25, 0.25), rng.uniform(1.15, 1.52), 0.15], F32)
            col = hex_rgb("#24ebe0")
        elif who == "kimi":
            origin = STAGE_SLOTS["kimi"][0] + np.array([rng.uniform(-0.25, 0.25), rng.uniform(1.08, 1.45), 0.15], F32)
            col = hex_rgb("#dce8ff")
        elif who == "chonk":
            origin = STAGE_SLOTS["chonk"][0] + np.array([rng.uniform(-0.40, 0.40), rng.uniform(1.25, 1.62), 0.32], F32)
            col = hex_rgb("#ff8c2c")
        else:
            origin = STAGE_SLOTS["gemma"][0] + np.array([rng.uniform(-0.28, 0.28), rng.uniform(1.25, 1.65), 0.18], F32)
            col = hex_rgb("#48ceff") if rng.random() < 0.55 else hex_rgb("#ff76c8")

        self._note_pos[idx] = origin
        self._note_vel[idx] = np.array(
            [rng.uniform(-0.16, 0.16), rng.uniform(0.36, 0.68) * (0.8 + 0.3 * strength), rng.uniform(-0.10, 0.12)],
            F32,
        )
        life = float(rng.uniform(1.5, 2.6))
        self._note_life[idx] = life
        self._note_max[idx] = life
        self._note_col[idx] = col * F32(0.80 + 0.24 * strength)

    def _burst_confetti(self) -> None:
        rng = self.rng
        pal = (
            hex_rgb("#34ecff"),
            hex_rgb("#ff4cc4"),
            hex_rgb("#ffcf44"),
            hex_rgb("#9e64ff"),
            hex_rgb("#3cf2a6"),
            hex_rgb("#ffffff"),
        )
        for i in range(self._n_conf):
            self._conf_pos[i] = np.array(
                [rng.uniform(-4.4, 4.4), rng.uniform(3.4, 4.8), rng.uniform(-2.0, 2.2)],
                F32,
            )
            self._conf_vel[i] = np.array(
                [rng.uniform(-0.75, 0.75), rng.uniform(-0.85, -0.30), rng.uniform(-0.45, 0.65)],
                F32,
            )
            life = float(rng.uniform(2.8, 5.2))
            self._conf_life[i] = life
            self._conf_max[i] = life
            self._conf_col[i] = pal[int(rng.integers(0, len(pal)))]

    # ------------------------------------------------------------------ director
    def _pick_next_shot(
        self,
        *,
        is_drop: bool,
        is_breakdown: bool,
        section: str,
        lead_env: float,
        bass_env: float,
        break_env: float,
        pad_env: float,
    ) -> None:
        """Procedurally choose the next live-concert camera angle without looping."""
        rng = self.rng
        prev = self._shot_idx
        sec_l = section.lower()

        # Weights for [wide_hero, rhythm_power, melodic_keys, frontline_trio, balcony_crane]
        w = np.array([1.05, 1.25, 1.30, 1.30, 1.05], dtype=np.float64)
        if is_breakdown or "breakdown" in sec_l or "outro" in sec_l or "groove" in sec_l or pad_env > 0.52:
            # Melodic liquid groove/breakdown -> Dipsy's open-lid Grand Piano + Neon's synths!
            w = np.array([0.70, 0.65, 2.65, 0.85, 1.65], dtype=np.float64)
        elif is_drop and (bass_env > 0.45 or break_env > 0.48):
            # Heavy break/bass drop -> Rhythm Powerhouse (Chonk+Kimi+Inky) & Frontline Star Trio!
            w = np.array([0.85, 2.35, 0.75, 2.20, 1.00], dtype=np.float64)
        elif lead_env > 0.44:
            # Melodic solo -> Frontline Star Trio & Melodic Keys Showcase!
            w = np.array([0.80, 0.95, 2.10, 2.25, 0.85], dtype=np.float64)

        if 0 <= prev < 5:
            w[prev] *= 0.02  # never cut to the identical angle back-to-back
        if len(self._shot_history) >= 2:
            w[self._shot_history[-2]] *= 0.35

        probs = w / w.sum()
        nxt = int(rng.choice(5, p=probs))
        self._shot_idx = nxt
        self._shot_history.append(nxt)
        if len(self._shot_history) > 6:
            self._shot_history.pop(0)

        self._shot_t = 0.0
        self._shot_side = -1.0 if rng.random() < 0.5 else 1.0
        self._shot_dir = -1.0 if rng.random() < 0.5 else 1.0
        self._shot_fov_off = float(rng.uniform(-2.0, 2.0))
        self._shot_roll = float(rng.uniform(-0.024, 0.024)) if is_drop else float(rng.uniform(-0.008, 0.008))

        if is_breakdown:
            self._shot_bars_left = int(rng.integers(4, 8))
            self._shot_dur = float(rng.uniform(7.5, 11.5))
        elif is_drop:
            self._shot_bars_left = int(rng.integers(4, 7))
            self._shot_dur = float(rng.uniform(6.0, 9.5))
        else:
            self._shot_bars_left = int(rng.integers(4, 8))
            self._shot_dur = float(rng.uniform(7.0, 10.5))

        self._cam_cut_pending = True

    def _update_camera(self, W: int, H: int) -> Camera3D:
        t = self.t
        u = clamp(self._shot_t / max(self._shot_dur, 1.0), 0.0, 1.0)
        su = u * u * (3.0 - 2.0 * u)
        dx = float(self._drift_x.value())
        dy = float(self._drift_y.value())
        dz = float(self._drift_z.value())

        shake_x = self._cam_shake * 0.042 * math.sin(t * 53.0)
        shake_y = self._cam_shake * 0.042 * math.cos(t * 47.0)

        shot = self._shot_idx
        side = self._shot_side
        d = self._shot_dir

        if shot == 0:
            # Wide Full-Band Stage Hero: ALL 7 LLM-tans clearly framed across 3 tiers!
            pan = (su - 0.5) * 0.68 * d + dx * 0.22
            push = (su - 0.5) * 0.32
            pos = (pan + shake_x, 2.52 + dy * 0.14 + shake_y, 6.95 - push + dz * 0.14)
            tgt = (pan * 0.18, 1.38 + dy * 0.05, -0.35)
            fov = 50.5 + self._shot_fov_off * 0.5
            roll = 0.006 * math.sin(t * 0.45)

        elif shot == 1:
            # Rhythm Powerhouse: Stage-right elevated sweep framing Chonk (drums) + Neon + Kimi (bass) + Inky (violin)
            # Sightline from x=+2.22 passes completely clear to the right of Gemma!
            pan = (su - 0.5) * 0.72 * d + dx * 0.16
            pos = (2.22 + pan + shake_x, 2.40 + dy * 0.12 + shake_y, 3.88 - su * 0.28)
            tgt = (1.16 + pan * 0.18, 1.44, -0.82)
            fov = 51.0 + self._shot_fov_off
            roll = self._shot_roll

        elif shot == 2:
            # Melodic Keys Showcase:
            if side >= 0.0:
                # Unobstructed Stage-Left Carnegie Hero of Dipsy & open-lid golden-harp Grand Piano (+ Chonk behind!)
                pan = (su - 0.5) * 0.62 * d
                pos = (-3.72 + pan + shake_x, 2.02 + dy * 0.12 + shake_y, 2.52 - su * 0.24)
                tgt = (-2.96, 1.36, -0.78)
                fov = 47.5 + self._shot_fov_off * 0.6
            else:
                # Elevated Melodic Tier wide showcase: Dipsy (Grand Piano) + Chonk (Drums) + Neon (Dual Synths)!
                pan = (su - 0.5) * 0.92 * d + dx * 0.16
                pos = (-1.12 + pan + shake_x, 2.74 + dy * 0.12 + shake_y, 4.78 - su * 0.28)
                tgt = (-0.88 + pan * 0.20, 1.48, -1.04)
                fov = 51.5 + self._shot_fov_off
            roll = 0.007 * math.sin(t * 0.5)

        elif shot == 3:
            # Frontline Star Trio: Low-angle rock-concert hero of Mini (guitar), Gemma (keytar+point!), Kimi (bass)!
            pan = (su - 0.5) * 0.84 * d + dx * 0.16
            pos = (0.08 + pan + shake_x, 1.36 + dy * 0.10 + shake_y, 4.62 - su * 0.30)
            tgt = (0.06 + pan * 0.18, 1.32, 0.62)
            fov = 48.0 + self._shot_fov_off
            roll = self._shot_roll

        else:
            # Sweeping Balcony Crane: Elevated diagonal concert hall glide over the whole band!
            ang = side * (0.44 + (su - 0.5) * 0.34 * d)
            dist = 6.75 - su * 0.32
            pos = (math.sin(ang) * dist + shake_x, 3.42 + dy * 0.16 + shake_y, math.cos(ang) * dist)
            tgt = (0.0, 1.36, -0.45)
            fov = 50.0 + self._shot_fov_off
            roll = -0.014 * math.sin(ang)

        return self._cam.update(pos=pos, target=tgt, fov_deg=fov, roll=roll, W=W, H=H)

    # ------------------------------------------------------------------ update
    def update(self, dt: float, telem: Telemetry | None = None):
        super().update(dt, telem)
        dt_c = min(0.08, max(0.0, float(dt)))
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)

        self._drift_x.step(dt_c)
        self._drift_y.step(dt_c)
        self._drift_z.step(dt_c)
        self._kit.step(dt_c)

        kick = _safe_f(getattr(telem, "kick_env", 0.0), 0.0, 0.0, 1.0)
        snare = _safe_f(getattr(telem, "snare_env", 0.0), 0.0, 0.0, 1.0)
        hat = _safe_f(getattr(telem, "hat_env", 0.0), 0.0, 0.0, 1.0)
        brk = _safe_f(getattr(telem, "break_env", 0.0), 0.0, 0.0, 1.0)
        bass = _safe_f(getattr(telem, "bass_env", 0.0), 0.0, 0.0, 1.0)
        sub = _safe_f(getattr(telem, "sub_env", 0.0), 0.0, 0.0, 1.0)
        lead = _safe_f(getattr(telem, "lead_env", 0.0), 0.0, 0.0, 1.0)
        pad = _safe_f(getattr(telem, "pad_env", 0.35), 0.35, 0.0, 1.0)
        fx = _safe_f(getattr(telem, "fx_env", 0.15), 0.15, 0.0, 1.0)
        energy = _safe_f(getattr(telem, "energy", 0.45), 0.45, 0.0, 1.0)
        is_drop = bool(getattr(telem, "is_drop", False))
        is_breakdown = bool(getattr(telem, "is_breakdown", False))
        bar_idx = int(getattr(telem, "bar_index", 0) or 0)
        track_idx = int(getattr(telem, "track_index", 0) or 0)
        section = str(getattr(telem, "section", "") or "")
        k_hits = int(getattr(telem, "kick_hits", 0) or 0)
        s_hits = int(getattr(telem, "snare_hits", 0) or 0)

        a_fast = 1.0 - math.exp(-dt_c * 24.0)
        a_med = 1.0 - math.exp(-dt_c * 12.0)
        a_slow = 1.0 - math.exp(-dt_c * 5.0)
        self._kick_s += (kick - self._kick_s) * a_fast
        self._snare_s += (snare - self._snare_s) * a_fast
        self._hat_s += (hat - self._hat_s) * a_fast
        self._break_s += (brk - self._break_s) * a_med
        self._bass_s += (bass - self._bass_s) * a_med
        self._sub_s += (sub - self._sub_s) * a_med
        self._lead_s += (lead - self._lead_s) * a_med
        self._pad_s += (pad - self._pad_s) * a_slow
        self._fx_s += (fx - self._fx_s) * a_med
        self._energy_s += (energy - self._energy_s) * a_slow

        if self._last_snare_hits >= 0 and s_hits > self._last_snare_hits:
            self._drum_alt ^= 1
            self._kit.strike(snare=0.95, ride=0.45 if is_drop else 0.20)
            if is_drop and self._drum_alt == 0:
                self._cam_shake = max(self._cam_shake, 0.42)
        elif snare > 0.62:
            self._kit.strike(snare=0.55)
        if self._last_kick_hits >= 0 and k_hits > self._last_kick_hits:
            if is_drop and self.rng.random() < 0.28:
                self._kit.strike(crash=0.88)
            if brk > 0.55:
                self._kit.strike(tom=0.75)
        self._last_kick_hits = k_hits
        self._last_snare_hits = s_hits

        drop_entered = is_drop and not self._was_drop
        brk_entered = is_breakdown and not self._was_breakdown
        track_changed = (self._last_track >= 0) and (track_idx != self._last_track)
        sec_changed = bool(self._last_section) and (section != self._last_section)
        self._was_drop = is_drop
        self._was_breakdown = is_breakdown
        self._last_track = track_idx
        self._last_section = section

        if drop_entered:
            self._kit.strike(crash=1.20, snare=0.95)
            self._cam_shake = max(self._cam_shake, 0.80)
            self._gemma_hype_t = float(self.rng.uniform(2.6, 4.4))
            if LOOKS[self._look_key()]["has_confetti"]:
                self._burst_confetti()
        elif is_drop and LOOKS[self._look_key()]["has_confetti"] and float(self._conf_life.max()) < 0.85:
            self._burst_confetti()

        if is_drop and self._gemma_hype_t <= 0.0 and self.rng.random() < dt_c * 0.24:
            self._gemma_hype_t = float(self.rng.uniform(1.8, 3.2))
        self._gemma_hype_t = max(0.0, self._gemma_hype_t - dt_c)
        self._cam_shake *= math.exp(-dt_c * 9.5)

        # Camera director timing (bar-aware + duration-bounded, non-looping!)
        self._shot_t += dt_c
        bar_adv = (self._last_bar >= 0) and (bar_idx > self._last_bar)
        self._last_bar = bar_idx
        if bar_adv:
            self._shot_bars_left -= 1

        need_cut = False
        if self._shot_t >= self._shot_dur:
            need_cut = True
        elif self._shot_t >= 4.2 and (drop_entered or brk_entered or track_changed or sec_changed):
            need_cut = True
        elif self._shot_t >= 5.0 and self._shot_bars_left <= 0:
            need_cut = True

        if need_cut:
            self._pick_next_shot(
                is_drop=is_drop, is_breakdown=is_breakdown, section=section,
                lead_env=self._lead_s, bass_env=self._bass_s, break_env=self._break_s, pad_env=self._pad_s,
            )

        self._blink_t -= F32(dt_c)
        reset_b = self._blink_t < F32(-0.12)
        if reset_b.any():
            self._blink_t[reset_b] = self.rng.uniform(2.8, 5.6, int(reset_b.sum())).astype(F32)

        self._note_cd -= dt_c
        if self._note_cd <= 0.0:
            weights = np.array(
                [
                    0.35 + 1.4 * self._pad_s + 0.9 * self._lead_s,
                    0.35 + 1.3 * self._lead_s + 0.8 * self._pad_s,
                    0.30 + 1.2 * self._pad_s + 1.1 * self._fx_s,
                    0.28 + 1.3 * self._lead_s + 0.6 * self._energy_s,
                    0.32 + 1.2 * self._lead_s + (0.9 if is_drop else 0.2),
                    0.24 + 1.1 * self._bass_s + 0.7 * self._sub_s,
                    0.18 + 0.8 * self._snare_s + 0.5 * self._break_s,
                ],
                dtype=np.float64,
            )
            who = ("inky", "dipsy", "neon", "mini", "gemma", "kimi", "chonk")[int(self.rng.choice(7, p=weights / weights.sum()))]
            self._spawn_note(who, max(self._energy_s, self._lead_s, self._pad_s))
            self._note_cd = float(self.rng.uniform(0.22, 0.46)) / max(0.75, 0.65 + 0.85 * self._energy_s)

        alive = self._note_life > F32(0.0)
        if alive.any():
            self._note_life[alive] -= F32(dt_c)
            self._note_pos[alive] += self._note_vel[alive] * F32(dt_c)
            self._note_pos[alive, 0] += F32(0.16 * dt_c) * np.sin(F32(self.t * 3.4) + np.arange(self._n_notes, dtype=F32)[alive])

        c_alive = self._conf_life > F32(0.0)
        if c_alive.any():
            self._conf_life[c_alive] -= F32(dt_c)
            self._conf_pos[c_alive] += self._conf_vel[c_alive] * F32(dt_c)
            self._conf_pos[c_alive, 0] += F32(0.32 * dt_c) * np.sin(F32(self.t * 3.8) + self._conf_ph[c_alive])

    # ------------------------------------------------------------------ musicians
    def _musician_vis_and_lod(self, cam: Camera3D, pos: np.ndarray, fb_w: int) -> tuple[bool, int]:
        """Frustum-cull off-screen musicians and pick crisp LOD (1 close-up, 0 wide 7-girl shot)."""
        sx, _, zc, ok = cam.project(pos + np.array([0.0, 1.05, 0.0], F32))
        if not bool(ok):
            return False, 0
        sxf, zf = float(sx), float(zc)
        if sxf < -fb_w * 0.24 or sxf > fb_w * 1.24 or zf > 28.0:
            return False, 0
        return True, (1 if zf < 4.95 else 0)

    def _expr_for(self, idx: int, base: str) -> str:
        return "blink" if float(self._blink_t[idx]) < 0.0 else base

    def _draw_all_musicians_and_instruments(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look_key: str,
        look: dict,
        telem: Telemetry,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        cu_lights: list,
    ) -> None:
        t = self.t
        beat_ph = _safe_f(getattr(telem, "beat_phase", 0.0), 0.0, 0.0, 1.0)
        is_drop = bool(getattr(telem, "is_drop", False))
        chord_midi = int(getattr(telem, "chord_root_midi", 57) or 57)
        waveform = getattr(telem, "waveform", np.zeros(64, F32))

        bop = math.sin(beat_ph * math.tau)
        kick_bop = self._kick_s * 0.055
        sway_slow = math.sin(t * 2.1)

        handheld_items: list[tuple] = []
        inky_info: tuple | None = None

        # --- 1. CHONK (Center-Back Drum Riser) + Batched 3D Drum Kit + Drumsticks! ---
        p_chonk, y_chonk, sc_chonk, _ = STAGE_SLOTS["chonk"]
        vis_ch, lod_ch = self._musician_vis_and_lod(cam, p_chonk, fb.W)
        if vis_ch:
            hit_l = (self._snare_s > 0.34) or (self._drum_alt == 0 and self._break_s > 0.42)
            hit_r = (self._hat_s > 0.34) or (self._drum_alt == 1 and self._break_s > 0.42)
            draw_chonk_3d(
                fb, cam, p_chonk, yaw=y_chonk + 0.08 * math.sin(t * 3.8),
                pitch=0.06 + 0.08 * self._kick_s, roll=0.05 * bop,
                scale=sc_chonk,
                expr=self._expr_for(0, "hype" if (is_drop or self._snare_s > 0.55) else "happy"),
                arm_l="drum_hit" if hit_l else "drum_up",
                arm_r="drum_hit" if hit_r else "drum_up",
                head_bob=0.035 * bop + 0.045 * self._kick_s,
                hair_sway=0.14 * math.sin(t * 6.5) + 0.12 * self._snare_s,
                light_dir=light_dir, point_lights=cu_lights if lod_ch else (),
                t=t, seated=True, lod=lod_ch,
            )
            Rc = rot_y(y_chonk)
            lh_w = p_chonk + F32(sc_chonk) * (Rc @ np.array([-0.24, 0.68 if hit_l else 1.00, 0.34], F32))
            rh_w = p_chonk + F32(sc_chonk) * (Rc @ np.array([0.24, 0.68 if hit_r else 1.00, 0.34], F32))
            lt_w = self._kit.to_world(self._kit.loc["snare"] + np.array([0.0, 0.09 if hit_l else 0.30, 0.0], F32))
            rt_w = self._kit.to_world(self._kit.loc["tom_mid" if is_drop else "hihat"] + np.array([0.0, 0.10 if hit_r else 0.28, 0.0], F32))
            draw_line_3d(fb, cam, np.stack((lh_w, rh_w)), np.stack((lt_w, rt_w)), hex_rgb("#fff0c8"), width_px=1.25, mat_id=MAT_WOOD)
        self._kit.draw(
            fb, cam, look_key, look, light_dir, light_col,
            kick_env=self._kick_s, snare_env=self._snare_s, hat_env=self._hat_s, break_env=self._break_s, t=t,
        )

        # --- 2. DIPSY (Mid-Left Wing) at Open-Lid 3D Concert Grand Piano! ---
        p_dipsy, y_dipsy, sc_dipsy, _ = STAGE_SLOTS["dipsy"]
        vis_dp, lod_dp = self._musician_vis_and_lod(cam, p_dipsy, fb.W)
        if vis_dp:
            draw_dipsy_3d(
                fb, cam, p_dipsy, yaw=y_dipsy + 0.05 * math.sin(t * 1.9),
                pitch=0.05 + 0.05 * self._pad_s, roll=0.04 * math.sin(t * 2.2),
                scale=sc_dipsy, expr=self._expr_for(1, "happy" if self._lead_s > 0.42 else "idle"),
                arm_l="piano", arm_r="piano",
                head_bob=0.025 * math.sin(t * 3.4) + 0.02 * self._lead_s,
                hair_sway=0.08 * sway_slow,
                light_dir=light_dir, point_lights=cu_lights if lod_dp else (),
                t=t, seated=True, lod=lod_dp,
            )

        # --- 3. NEON-CHAN (Mid-Right Synth Riser) on Glowing Dual-Tier Synth Station! ---
        p_neon, y_neon, sc_neon, _ = STAGE_SLOTS["neon"]
        vis_ne, lod_ne = self._musician_vis_and_lod(cam, p_neon, fb.W)
        if vis_ne:
            draw_neon_3d(
                fb, cam, p_neon, yaw=y_neon + 0.06 * math.sin(t * 2.4),
                pitch=0.03 + 0.04 * self._pad_s, roll=0.03 * bop,
                scale=sc_neon, outfit="street",
                expr=self._expr_for(2, "wink" if self._fx_s > 0.55 else ("happy" if is_drop else "smug")),
                arm_l="piano",
                arm_r="wave" if (is_drop and math.sin(t * 1.1) > 0.60) else "piano",
                head_bob=0.028 * bop + kick_bop * 0.6,
                hair_sway=0.10 * math.sin(t * 3.2),
                light_dir=light_dir, point_lights=cu_lights if lod_ne else (),
                t=t, lod=lod_ne,
            )

        # Piano golden harp strings + rippling keys & Neon's live holographic synth waveform + pads
        self._keys_fx.draw(fb, cam, chord_midi, waveform, self._lead_s, self._pad_s, self._fx_s, t)

        # --- 4. INKY (Stage-Right Wing Riser) + Electric Violin & Rippling Ink Pool! ---
        p_inky, y_inky, sc_inky, _ = STAGE_SLOTS["inky"]
        vis_in, lod_in = self._musician_vis_and_lod(cam, p_inky, fb.W)
        if vis_in:
            in_yaw = y_inky + 0.07 * math.sin(t * 1.7)
            draw_inky_3d(
                fb, cam, p_inky, yaw=in_yaw,
                pitch=0.02, roll=0.05 * math.sin(t * 2.5),
                scale=sc_inky, expr=self._expr_for(3, "happy" if self._pad_s > 0.50 else "idle"),
                arm_l="violin_l", arm_r="violin_r",
                head_bob=0.022 * math.sin(t * 2.8),
                hair_sway=0.10 * math.sin(t * 2.6 + 0.7),
                light_dir=light_dir, point_lights=cu_lights if lod_in else (),
                t=t, seated=False, lod=lod_in,
            )
            inky_info = (p_inky, in_yaw, sc_inky)

        # --- 5. MINI-CHAN (Front-Left) + Sleek Black/White/Teal Electric Lead Guitar! ---
        p_mini, y_mini, sc_mini, _ = STAGE_SLOTS["mini"]
        vis_mi, lod_mi = self._musician_vis_and_lod(cam, p_mini, fb.W)
        if vis_mi:
            mi_yaw = y_mini + 0.09 * math.sin(t * 2.6)
            draw_mini_3d(
                fb, cam, p_mini, yaw=mi_yaw,
                pitch=-0.03 - self._lead_s * 0.08, roll=0.045 * bop,
                scale=sc_mini,
                expr=self._expr_for(4, "hype" if (is_drop and self._lead_s > 0.45) else ("smug" if self._energy_s > 0.5 else "idle")),
                arm_l="guitar_l", arm_r="guitar_r",
                head_bob=0.030 * bop + kick_bop,
                hair_sway=0.12 * math.sin(t * 4.2 + 0.4),
                light_dir=light_dir, point_lights=cu_lights if lod_mi else (),
                t=t, seated=False, lod=lod_mi,
            )
            Rm = rot_y(mi_yaw)
            g_anchor = p_mini + F32(sc_mini) * (Rm @ np.array([0.02, 0.93 + 0.02 * bop, 0.22], F32))
            handheld_items.append(("guitar", g_anchor, mi_yaw, -0.24 - 0.12 * self._lead_s, 0.05, sc_mini * 0.84, self._lead_s + 0.35 * self._energy_s))

        # --- 6. KIMI-CHAN (Front-Right) + Monochrome White-Piped Electric Bass Guitar! ---
        p_kimi, y_kimi, sc_kimi, _ = STAGE_SLOTS["kimi"]
        vis_ki, lod_ki = self._musician_vis_and_lod(cam, p_kimi, fb.W)
        if vis_ki:
            ki_yaw = y_kimi + 0.08 * math.sin(t * 2.2 + 1.2)
            draw_kimi_3d(
                fb, cam, p_kimi, yaw=ki_yaw,
                pitch=0.02 + 0.04 * self._sub_s, roll=-0.045 * bop,
                scale=sc_kimi, expr=self._expr_for(5, "happy" if (self._bass_s > 0.48 or is_drop) else "idle"),
                arm_l="guitar_l", arm_r="guitar_r",
                head_bob=0.034 * bop + 0.04 * self._bass_s,
                hair_sway=0.18 * math.sin(t * 3.4) + 0.18 * self._sub_s,
                light_dir=light_dir, point_lights=cu_lights if lod_ki else (),
                t=t, seated=False, lod=lod_ki,
            )
            Rk = rot_y(ki_yaw)
            b_anchor = p_kimi + F32(sc_kimi) * (Rk @ np.array([0.02, 0.92 + 0.02 * bop, 0.22], F32))
            handheld_items.append(("bass", b_anchor, ki_yaw, -0.22 - 0.10 * self._bass_s, 0.05, sc_kimi * 0.84, self._bass_s + 0.45 * self._sub_s))

        # --- 7. GEMMA-CHAN (Front-Center Star!) + Luminous Cyan/Pink Keytar (+ Drop Point Hype!) ---
        p_gemma, y_gemma, sc_gemma, _ = STAGE_SLOTS["gemma"]
        vis_gm, lod_gm = self._musician_vis_and_lod(cam, p_gemma, fb.W)
        if vis_gm:
            hype_now = (self._gemma_hype_t > 0.0) or (is_drop and self._lead_s > 0.56)
            gm_yaw = y_gemma + 0.08 * math.sin(t * 2.3)
            draw_gemma_3d(
                fb, cam, p_gemma, yaw=gm_yaw,
                pitch=-0.08 if hype_now else (-0.035 * self._lead_s), roll=0.042 * bop,
                scale=sc_gemma, outfit="sailor",
                expr=self._expr_for(6, "hype" if hype_now else ("smug" if self._energy_s > 0.42 else "happy")),
                arm_l="guitar_l", arm_r="point" if hype_now else "guitar_r",
                head_bob=0.034 * bop + kick_bop,
                hair_sway=0.14 * math.sin(t * 3.8 + 0.5),
                light_dir=light_dir, point_lights=cu_lights if lod_gm else (),
                t=t, seated=False, lod=lod_gm,
            )
            Rg = rot_y(gm_yaw)
            kt_anchor = p_gemma + F32(sc_gemma) * (Rg @ np.array([0.00, 0.94 + 0.02 * bop, 0.23], F32))
            handheld_items.append(("keytar", kt_anchor, gm_yaw, -0.20 - 0.10 * self._lead_s, 0.10, sc_gemma * 0.84, self._lead_s + (0.45 if hype_now else 0.15)))

        # Single batched draw call for Guitar + Bass + Keytar + Electric Violin + Bow + Ink Ripples!
        self._handheld.draw_batch(
            fb, cam, look, light_dir, light_col, handheld_items, inky_info, self._pad_s, self._lead_s, t,
        )

    def _draw_atmosphere_and_vfx(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, telem: Telemetry, mode: str) -> None:
        t = self.t
        is_drop = bool(getattr(telem, "is_drop", False))
        st = fb.get_stamper()

        draw_stage_spotlights(fb, cam, look, t, self._energy_s, self._kick_s, is_drop, mode=mode)

        n_alpha = np.clip(self._note_life / np.maximum(self._note_max, F32(0.1)), F32(0.0), F32(1.0))
        n_alpha = np.clip(np.minimum(n_alpha * F32(2.6), (F32(1.0) - n_alpha) * F32(5.5)), F32(0.0), F32(1.0)) * (self._note_life > F32(0.0)).astype(F32)
        draw_floating_music_notes(fb, cam, self._note_pos, self._note_col, n_alpha)

        mpos = self._mote_base.copy()
        mpos[:, 0] += F32(0.22) * np.sin(F32(t * 0.62) + self._mote_ph)
        mpos[:, 1] += F32(0.16) * np.cos(F32(t * 0.52) + self._mote_ph * F32(1.3))
        mx, my, md, mok = cam.project(mpos)
        if mok.any():
            mi = np.flatnonzero(mok)
            mpal = np.stack((look["spot_a"], look["spot_b"], look["spot_d"]), axis=0)
            tw = F32(0.20) + F32(0.22) * np.maximum(F32(0.0), np.sin(F32(t * 2.2) + self._mote_ph[mi]))
            st.soft_splat(fb, mx[mi], my[mi], md[mi], np.full(len(mi), F32(0.90), F32), mpal[self._mote_ci[mi]] * tw[:, None], additive=True, mat_id=MAT_GLOW)

        c_alive = self._conf_life > F32(0.0)
        if look["has_confetti"] and c_alive.any():
            ci = np.flatnonzero(c_alive)
            cx, cy, cd, cok = cam.project(self._conf_pos[ci])
            if cok.any():
                vi = ci[cok]
                vx, vy, vd = cx[cok], cy[cok], cd[cok]
                fade = np.clip(self._conf_life[vi] / np.maximum(self._conf_max[vi], F32(0.1)), F32(0.0), F32(1.0))
                shimmer = F32(0.55) + F32(0.45) * np.abs(np.sin(F32(t * 8.5) + self._conf_ph[vi]))
                r_px = np.clip(cam.pixel_radius(F32(0.072), vd), F32(0.8), F32(1.9))
                st.stamp_discs(fb, vx, vy, vd, r_px, self._conf_col[vi] * (fade * shimmer)[:, None], mat_id=MAT_GLOW, additive=False)

    # ------------------------------------------------------------------ render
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
        cam = self._update_camera(W, H)

        # Flattering front-of-house concert key light for characters -> bright luminous anime faces at 0 extra cost!
        char_light_dir = normalize3((0.16, 0.42, 0.89))
        light_dir = normalize3((0.16, 0.82, 0.55))
        light_col = look["spot_d"] * F32(0.92 + 0.14 * self._energy_s)

        cu_lights = [
            (np.array([0.0, 2.8, 3.6], F32), look["spot_d"] * F32(0.45 + 0.10 * self._kick_s), 9.5),
        ]
        stage_lights = [
            (np.array([0.0, 3.6, 2.2], F32), look["spot_d"] * F32(0.95), 9.0),
        ]

        # 1. Venue World Backdrop (Jazz Club / Starlight Rooftop Skyline / Prism Arena) + Glossy Floor
        render_venue_backdrop(
            fb, cam, look, self.t,
            kick_env=self._kick_s, pad_env=self._pad_s, energy=self._energy_s, mode=mode,
        )

        # 2. Single-Batch Tiered Stage + Piano Body + Synth Rig + Drum Stands + Mic + EQ + Fairy Lights
        fft_b = getattr(telem, "fft_bands", np.zeros(16, F32))
        draw_concert_stage(
            fb, cam, look_key, look, light_dir, light_col, stage_lights,
            fft_bands=fft_b, energy=self._energy_s, kick_env=self._kick_s, t=self.t, mode=mode,
        )

        # 3. All 7 LLM-tans + Batched Dynamic Drums, Piano/Synth FX, Guitar, Keytar, Bass & Electric Violin!
        self._draw_all_musicians_and_instruments(
            fb, cam, look_key, look, telem, char_light_dir, light_col, cu_lights,
        )

        # 4. Volumetric Overhead Multi-Color Spotlights + Floating Music Notes + Motes + Confetti
        self._draw_atmosphere_and_vfx(fb, cam, look, telem, mode)

        # 5. Fast StasisKit-grade Post-Processing: Silky Bloom, Filmic Tonemap, Vignette
        rgb = add_bloom(
            fb.rgb,
            threshold=0.72,
            strength=0.32 if mode == "blocks" else 0.18,
            radius=2,
        )
        rgb = tonemap_soft(rgb, exposure=look["exposure"])
        rgb = apply_vignette(rgb, strength=look["vignette"])
        fb.rgb[:] = rgb

        # 6. Semantic StasisKit-grade ASCII / Half-Block Blit + Temporal Hysteresis
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.26,
            gamma=0.90,
            floor=0.052,
            bgfill=0.32,
        )
        self.draw_overlay(cv, telem)
