# SPDX-License-Identifier: AGPL-3.0-or-later
"""Endless forward-streaming 3D procedural Grand Prix track, kart meshes, and MK64 landmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_TERRAIN,
    MAT_WATER,
    hex_rgb,
    normalize3,
    v3,
)


# ---------------------------------------------------------------------------
# Color palettes & helpers
# ---------------------------------------------------------------------------
def _hsv_rgb(h: float, s: float, v: float) -> np.ndarray:
    h = (h % 1.0) * 6.0
    i = int(h)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return np.array([r, g, b], F32)


# 5 rich jewel-tone MK64 Rainbow Road lane hues (saturated, zero white blowout!)
RAINBOW_LANES = np.array(
    [
        hex_rgb("#d9265a"),  # ruby crimson
        hex_rgb("#e07c18"),  # amber gold
        hex_rgb("#1eb864"),  # emerald
        hex_rgb("#189ee0"),  # electric cerulean
        hex_rgb("#8836e0"),  # cosmic violet
    ],
    F32,
)

# 4-color Google pin palette for Gemma-chan's racing stripe
GEMMA_STRIPE = np.array(
    [
        hex_rgb("#ea4335"),
        hex_rgb("#fbbc05"),
        hex_rgb("#34a853"),
        hex_rgb("#4285f4"),
    ],
    F32,
)


# ---------------------------------------------------------------------------
# Endless Seeded Forward-Streaming Procedural Grand Prix Track
# ---------------------------------------------------------------------------
@dataclass
class _SectorSpan:
    s0: float
    s1: float
    kind: str       # drag_straight, hill_straight, scenic_bridge, sweep_left, sweep_right, s_chicane, banked_left, banked_right
    vibe: str       # variant-specific procedural biome/scenery vibe


class StreamingTrack:
    """True forward-streaming procedural 3D Grand Prix circuit with generous straightaways,
    balanced left & right turns, rolling hills, evolving landmarks, and constant O(1) RAM.

    Coordinate convention:
      - Positions stored in `float64` (`_pos`) for infinite-distance precision; caller
        subtracts a camera-local origin before converting to `float32` so zero jitter
        occurs even after hours of racing!
      - Signed curvature `curv > 0` turns RIGHT; `curv < 0` turns LEFT; `curv == 0` is STRAIGHT.
      - Right-handed Y-up frame: `right = cross(fwd, world_up)`, `up = cross(right, fwd)`.
    """

    def __init__(self, variant: str = "rainbow_road", seed: int | None = None):
        self.variant = variant
        v_salt = {"rainbow_road": 6401, "koopa_coast": 6402, "royal_raceway": 6403}.get(variant, 6401)
        base_seed = (int(seed) * 131 + v_salt) if seed is not None else v_salt
        self._rng = np.random.default_rng(base_seed)

        self.ds: float = 2.0
        self.half_w: float = 5.4
        self.curb_w: float = 0.85
        self.lap_length: float = 520.0

        # Sliding buffers indexed from `self._idx0` (`s = (self._idx0 + i) * ds`)
        self._idx0: int = 0
        self._pos: list[np.ndarray] = []     # float64 (3,)
        self._curv: list[float] = []         # signed rad/unit (>0 right, <0 left)
        self._bank: list[float] = []         # inward bank rad
        self._vibe: list[str] = []           # per-node biome/coastal vibe

        # Cached contiguous numpy arrays rebuilt only when new nodes append or old nodes prune
        self._dirty: bool = True
        self._pos_arr: np.ndarray = np.zeros((0, 3), np.float64)
        self._fwd_arr: np.ndarray = np.zeros((0, 3), F32)
        self._right_arr: np.ndarray = np.zeros((0, 3), F32)
        self._up_arr: np.ndarray = np.zeros((0, 3), F32)
        self._curv_arr: np.ndarray = np.zeros((0,), F32)
        self._bank_arr: np.ndarray = np.zeros((0,), F32)
        self._vibe_code: np.ndarray = np.zeros((0,), U8)

        # Integration cursor at the leading edge of the generated track
        self._head_idx: int = 0
        self._head_x: float = 0.0
        self._head_y: float = 3.2 if variant == "koopa_coast" else 0.0
        self._head_z: float = 0.0
        self._head_psi: float = 0.0          # horizontal yaw (0 = +Z; dpsi/ds = -curv)
        self._sector_count: int = 0
        self._want_straight: bool = True     # strictly alternate straightaways & turns (~48% straight!)
        self._last_turn_sign: int = 1        # alternates left/right smoothly alongside heading balance
        self._next_gantry_s: float = 58.0
        self._next_item_s: float = 82.0
        self._next_boost_s: float = 34.0

        # Streaming world features (automatically pruned behind `s_cam - 25.0`)
        self.sectors: list[_SectorSpan] = []
        self.gantries: list[float] = []
        self.boost_pads: list[tuple[float, float, float, float]] = []   # (s, lat, w, len)
        self.item_rows: list[tuple[float, tuple[float, ...]]] = []    # (s, lats)
        self.rock_arches: list[float] = []                             # Koopa Coast sandstone arches
        self.trees: list[tuple[float, float, float, int]] = []        # (s, lat, scale, style)
        self.signs: list[tuple[float, float, int]] = []               # (s, lat, dir)
        self.castles: list[tuple[float, np.ndarray, float]] = []      # (s_anchor, pos_f64, scale)

        # Seed initial starting node at s = -20.0 so camera always has behind-pad
        self._idx0 = -10
        self._head_idx = -10
        self._head_z = -20.0
        for i in range(10):
            s = (self._idx0 + i) * self.ds
            self._append_node(0.0, self._head_y, s, 0.0, 0.0, self._default_vibe())
            self._head_idx += 1
        self._head_z = 0.0

        # Pre-stream initial 280 units ahead
        self.ensure_ahead(0.0, horizon=280.0)

    def _default_vibe(self) -> str:
        if self.variant == "koopa_coast":
            return "bay_right"
        if self.variant == "royal_raceway":
            return "castle_ridge"
        return "star_avenue"

    @staticmethod
    def _vibe_to_code(vibe: str) -> int:
        return {
            "bay_right": 0,
            "bay_left": 1,
            "ocean_causeway": 2,
            "castle_ridge": 0,
            "blossom_ave": 1,
            "emerald_forest": 2,
            "star_avenue": 0,
            "prism_wave": 1,
            "nebula_bridge": 2,
        }.get(vibe, 0)

    def _append_node(self, x: float, y: float, z: float, curv: float, bank: float, vibe: str) -> None:
        self._pos.append(np.array([x, y, z], dtype=np.float64))
        self._curv.append(float(curv))
        self._bank.append(float(bank))
        self._vibe.append(vibe)
        self._dirty = True

    def _pick_vibe(self) -> str:
        if self.variant == "koopa_coast":
            choices = ("bay_right", "ocean_causeway", "bay_left")
        elif self.variant == "royal_raceway":
            choices = ("castle_ridge", "blossom_ave", "emerald_forest")
        else:
            choices = ("star_avenue", "prism_wave", "nebula_bridge")
        return choices[int(self._rng.integers(0, len(choices)))]

    def _pick_next_sector(self) -> tuple[str, float, float, float, float, str]:
        """Return `(kind, length, peak_curv, y_target, hill_hump, vibe)`."""
        idx = self._sector_count
        self._sector_count += 1
        v = self.variant

        # Opening showcase sequence (48% straightaways + balanced LEFT and RIGHT curves!):
        #   0: Long opening straightaway (~165 units -> t≈0..4.8s: drag duel, gantry & active passing at --at 4.0!)
        #   1: Sweeping RIGHT curve (~84 units -> t≈5..7.5s)
        #   2: Long scenic hill straightaway (~110 units -> t≈7.5..11s)
        #   3: Sweeping LEFT curve (~90 units -> t≈11..13.5s)
        #   4: Scenic bridge straightaway (~105 units -> t≈13.5..17s)
        #   5: S-chicane (~92 units -> t≈17..20s)
        #   6: Sweeping LEFT curve (~106 units -> t≈20..23.5s: dramatic LEFT bend at --at 22.0!)
        if idx == 0:
            vibe = "bay_right" if v == "koopa_coast" else ("castle_ridge" if v == "royal_raceway" else "star_avenue")
            y0 = 2.8 if v == "koopa_coast" else 1.5
            hump = 1.4 if v == "koopa_coast" else (3.6 if v == "royal_raceway" else 4.8)
            return ("drag_straight", 215.0, 0.0, y0, hump, vibe)
        if idx == 1:
            vibe = "ocean_causeway" if v == "koopa_coast" else ("blossom_ave" if v == "royal_raceway" else "prism_wave")
            y1 = 2.2 if v == "koopa_coast" else 4.0
            self._last_turn_sign = 1
            return ("sweep_right", 96.0, 0.0185, y1, 0.8, vibe)
        if idx == 2:
            vibe = "bay_right" if v == "koopa_coast" else ("castle_ridge" if v == "royal_raceway" else "nebula_bridge")
            y2 = 3.8 if v == "koopa_coast" else (-1.0 if v == "royal_raceway" else -2.5)
            hump = 1.8 if v == "koopa_coast" else (4.2 if v == "royal_raceway" else 5.8)
            return ("hill_straight", 125.0, 0.0, y2, hump, vibe)
        if idx == 3:
            vibe = "bay_left" if v == "koopa_coast" else ("emerald_forest" if v == "royal_raceway" else "star_avenue")
            y3 = 2.6 if v == "koopa_coast" else 2.2
            self._last_turn_sign = -1
            return ("sweep_left", 96.0, -0.0185, y3, 1.0, vibe)
        if idx == 4:
            vibe = "ocean_causeway" if v == "koopa_coast" else ("blossom_ave" if v == "royal_raceway" else "prism_wave")
            y4 = 2.4 if v == "koopa_coast" else 3.2
            hump = 1.2 if v == "koopa_coast" else (3.0 if v == "royal_raceway" else 4.2)
            return ("scenic_bridge", 112.0, 0.0, y4, hump, vibe)
        if idx == 5:
            vibe = "bay_right" if v == "koopa_coast" else ("emerald_forest" if v == "royal_raceway" else "nebula_bridge")
            y5 = 3.2 if v == "koopa_coast" else 1.5
            self._last_turn_sign = 1
            return ("sweep_right", 94.0, 0.0175, y5, 1.2, vibe)
        if idx == 6:
            vibe = "bay_left" if v == "koopa_coast" else ("castle_ridge" if v == "royal_raceway" else "star_avenue")
            y6 = 3.6 if v == "koopa_coast" else 0.5
            self._last_turn_sign = -1
            self._want_straight = True
            return ("sweep_left", 145.0, -0.0205, y6, 1.8 if v != "koopa_coast" else 0.7, vibe)

        # Endless seeded procedural sector stream (~48% generous straightaways & 50/50 balanced L/R turns!)
        vibe = self._pick_vibe()
        if self._want_straight:
            self._want_straight = False
            kind = ("drag_straight", "hill_straight", "scenic_bridge")[int(self._rng.integers(0, 3))]
            length = float(self._rng.uniform(74.0, 114.0))
            if v == "koopa_coast":
                y_tgt = float(self._rng.uniform(1.6, 5.2))
                hump = float(self._rng.uniform(0.6, 2.2)) if kind != "drag_straight" else float(self._rng.uniform(0.2, 1.0))
            elif v == "royal_raceway":
                y_tgt = float(self._rng.uniform(-3.0, 7.5))
                hump = float(self._rng.uniform(2.2, 5.5)) if kind == "hill_straight" else float(self._rng.uniform(-1.5, 3.2))
            else:
                y_tgt = float(self._rng.uniform(-6.0, 11.0))
                hump = float(self._rng.uniform(3.5, 7.8)) if kind == "hill_straight" else float(self._rng.uniform(-3.5, 4.5))
            return (kind, length, 0.0, y_tgt, hump, vibe)

        self._want_straight = True
        # Balance net heading `self._head_psi` cleanly around 0 so LEFT and RIGHT curves stay 50/50!
        # Remember: `curv > 0` decreases `psi` (RIGHT); `curv < 0` increases `psi` (LEFT).
        if self._head_psi > 0.65:
            turn_sign = 1   # steered too far left -> curve RIGHT
        elif self._head_psi < -0.65:
            turn_sign = -1  # steered too far right -> curve LEFT
        else:
            # Flip sign with 78% probability so consecutive turns feel richly varied L/R!
            turn_sign = -self._last_turn_sign if float(self._rng.random()) < 0.78 else self._last_turn_sign
        self._last_turn_sign = turn_sign

        roll = float(self._rng.random())
        if roll < 0.24:
            kind = "s_chicane"
            length = float(self._rng.uniform(86.0, 118.0))
            peak_c = float(turn_sign) * float(self._rng.uniform(0.015, 0.021))
        elif roll < 0.44:
            kind = "banked_right" if turn_sign > 0 else "banked_left"
            length = float(self._rng.uniform(70.0, 96.0))
            peak_c = float(turn_sign) * float(self._rng.uniform(0.019, 0.025))
        else:
            kind = "sweep_right" if turn_sign > 0 else "sweep_left"
            length = float(self._rng.uniform(76.0, 112.0))
            peak_c = float(turn_sign) * float(self._rng.uniform(0.013, 0.019))

        if v == "koopa_coast":
            y_tgt = float(self._rng.uniform(1.8, 5.0))
            hump = float(self._rng.uniform(0.3, 1.4))
        elif v == "royal_raceway":
            y_tgt = float(self._rng.uniform(-2.5, 7.0))
            hump = float(self._rng.uniform(-1.5, 3.0))
        else:
            y_tgt = float(self._rng.uniform(-5.5, 10.5))
            hump = float(self._rng.uniform(-2.5, 4.5))
        return (kind, length, peak_c, y_tgt, hump, vibe)

    def _append_sector(self) -> None:
        kind, length, peak_c, y_tgt, hump, vibe = self._pick_next_sector()
        n_steps = max(12, int(round(length / self.ds)))
        actual_len = n_steps * self.ds
        s0 = self._head_idx * self.ds
        s1 = s0 + actual_len
        y_start = self._head_y
        bank_scale = 9.0 if self.variant == "rainbow_road" else 7.0

        for k in range(1, n_steps + 1):
            u = k / n_steps
            # Smooth C1 curvature profile per sector kind
            if kind in ("drag_straight", "hill_straight", "scenic_bridge"):
                c = 0.0
            elif kind == "s_chicane":
                # Balanced sinusoidal S-curve (starts left or right, finishes opposite!)
                env = math.sin(math.pi * u)
                c = peak_c * math.sin(math.tau * u) * (0.45 + 0.55 * env)
            else:
                # Fuller smooth curve envelope so sweeping turns hold steady curvature cleanly through the apex
                c = peak_c * (math.sin(math.pi * u) ** 0.65)

            # Integrate heading (`dpsi/ds = -c`, so c>0 turns RIGHT and c<0 turns LEFT!)
            self._head_psi -= c * self.ds
            # Smooth Hermite transition + raised-cosine hill crest/dip
            herm = u * u * (3.0 - 2.0 * u)
            crest = 0.5 * (1.0 - math.cos(math.tau * u))
            y_new = y_start + (y_tgt - y_start) * herm + hump * crest
            if self.variant == "koopa_coast":
                y_new = max(1.15, y_new)

            dy = y_new - self._head_y
            horiz = math.sqrt(max(0.25, self.ds * self.ds - dy * dy))
            self._head_x += math.sin(self._head_psi) * horiz
            self._head_z += math.cos(self._head_psi) * horiz
            self._head_y = y_new

            bank = max(-0.16, min(0.16, -c * bank_scale))
            self._append_node(self._head_x, self._head_y, self._head_z, c, bank, vibe)
            self._head_idx += 1

        span = _SectorSpan(s0, s1, kind, vibe)
        self.sectors.append(span)
        self._populate_sector_features(span, peak_c)

    def _populate_sector_features(self, span: _SectorSpan, peak_c: float) -> None:
        """Procedurally spawn gantries, boost pads, `?` item rows, arches, trees, signs & castles."""
        s0, s1, kind, vibe = span.s0, span.s1, span.kind, span.vibe
        is_straight = kind in ("drag_straight", "hill_straight", "scenic_bridge")

        # 1. Checkered Start/Finish & Sector Checkpoint Gantries (placed prominently on straightaways!)
        if is_straight and s1 >= self._next_gantry_s:
            gs = max(s0 + 18.0, min(s1 - 18.0, self._next_gantry_s))
            self.gantries.append(gs)
            self._next_gantry_s = gs + float(self._rng.uniform(240.0, 340.0))

        # 2. Glowing Chevron Turbo Boost Pads (generous drag strips on straightaways + apex exits!)
        while self._next_boost_s < s1 - 10.0:
            bs = max(s0 + 12.0, self._next_boost_s)
            if is_straight and float(self._rng.random()) < 0.55:
                # Twin parallel boost pads for thrilling side-by-side overtaking duels!
                self.boost_pads.append((bs, -2.05, 1.75, 5.8))
                self.boost_pads.append((bs, 2.05, 1.75, 5.8))
            else:
                lat = (-2.0, 0.0, 2.0)[int(self._rng.integers(0, 3))]
                self.boost_pads.append((bs, lat, 1.80, 5.6))
            self._next_boost_s = bs + float(self._rng.uniform(44.0, 74.0))

        # 3. Hovering Rotating `?` Item Box Rows
        while self._next_item_s < s1 - 12.0:
            is_s = max(s0 + 14.0, self._next_item_s)
            lats = (-3.0, -1.0, 1.0, 3.0) if (is_straight and float(self._rng.random()) < 0.5) else (-2.8, 0.0, 2.8)
            self.item_rows.append((is_s, lats))
            self._next_item_s = is_s + float(self._rng.uniform(76.0, 118.0))

        # 4. Koopa Coast Dramatic 3D Sandstone Rock Arches (span right over scenic stretches!)
        if self.variant == "koopa_coast" and (is_straight or kind in ("sweep_left", "sweep_right")):
            if float(self._rng.random()) < (0.75 if is_straight else 0.40):
                self.rock_arches.append(0.5 * (s0 + s1) + float(self._rng.uniform(-16.0, 16.0)))

        # 5. Roadside Curve Chevron Signs on outer edges of turns
        if not is_straight and abs(peak_c) > 0.011:
            n_signs = max(3, int((s1 - s0) / 18.0))
            for k in range(1, n_signs):
                ss = s0 + (s1 - s0) * (k / n_signs)
                # Look up exact curvature sign at ss
                ni = int(round(ss / self.ds)) - self._idx0
                if 0 <= ni < len(self._curv):
                    ck = self._curv[ni]
                    if abs(ck) > 0.008:
                        outer = -1.0 if ck > 0.0 else 1.0
                        self.signs.append((ss, outer * (self.half_w + self.curb_w + 1.1), 1 if ck > 0.0 else -1))

        # 6. Roadside Trees (Palms on Koopa Coast, Cherry Blossom & Emerald Meadow Trees on Royal Raceway)
        if self.variant == "koopa_coast":
            step = 11.5 if vibe != "ocean_causeway" else 18.0
            scur = s0 + float(self._rng.uniform(2.0, 6.0))
            while scur < s1 - 2.0:
                if vibe == "ocean_causeway":
                    # Sparse beach-post palms right on sandy bridge embankment
                    side = -1.0 if float(self._rng.random()) < 0.5 else 1.0
                    lat = side * float(self._rng.uniform(7.2, 8.6))
                elif vibe == "bay_right":
                    side = -1.0 if float(self._rng.random()) < 0.55 else 1.0
                    lat = side * (float(self._rng.uniform(7.6, 13.5)) if side < 0 else float(self._rng.uniform(7.1, 8.8)))
                else:  # bay_left
                    side = 1.0 if float(self._rng.random()) < 0.55 else -1.0
                    lat = side * (float(self._rng.uniform(7.6, 13.5)) if side > 0 else float(self._rng.uniform(7.1, 8.8)))
                self.trees.append((scur, lat, float(self._rng.uniform(0.85, 1.38)), 0))
                scur += step + float(self._rng.uniform(-2.5, 3.0))

        elif self.variant == "royal_raceway":
            step = 7.5 if vibe == "blossom_ave" else (9.5 if vibe == "emerald_forest" else 13.5)
            scur = s0 + float(self._rng.uniform(1.5, 5.0))
            while scur < s1 - 2.0:
                for side in (-1.0, 1.0):
                    if vibe == "castle_ridge" and float(self._rng.random()) < 0.45:
                        continue
                    lat = side * float(self._rng.uniform(7.6, 15.8))
                    if vibe == "blossom_ave":
                        style = 1 if float(self._rng.random()) < 0.78 else 2
                    elif vibe == "emerald_forest":
                        style = 2 if float(self._rng.random()) < 0.80 else 1
                    else:
                        style = 1 if float(self._rng.random()) < 0.45 else 2
                    self.trees.append((scur + float(self._rng.uniform(-1.5, 1.5)), lat, float(self._rng.uniform(0.82, 1.32)), style))
                scur += step + float(self._rng.uniform(-1.8, 2.2))

            # Fairytale Princess Castle perched on a scenic hilltop beside castle_ridge or bridge stretches!
            if vibe == "castle_ridge" or (is_straight and float(self._rng.random()) < 0.45):
                c_s = 0.5 * (s0 + s1) + 28.0
                ni = min(len(self._pos) - 1, max(0, int(round(c_s / self.ds)) - self._idx0))
                p_ref = self._pos[ni]
                # Estimate local right vector from neighboring nodes
                n_prev = max(0, ni - 1)
                n_next = min(len(self._pos) - 1, ni + 1)
                fwd_est = normalize3((self._pos[n_next] - self._pos[n_prev]).astype(F32))
                right_est = normalize3(np.cross(fwd_est, np.array([0.0, 1.0, 0.0], F32)))
                c_side = 1.0 if (len(self.castles) % 2 == 0) else -1.0
                c_pos = p_ref + right_est.astype(np.float64) * (c_side * float(self._rng.uniform(30.0, 44.0))) + np.array([0.0, 3.0, 0.0], np.float64)
                self.castles.append((c_s, c_pos, float(self._rng.uniform(0.62, 0.82))))

    def ensure_ahead(self, s_cam: float, horizon: float = 210.0) -> None:
        """Stream new procedural sectors ahead of `s_cam + horizon` and prune old history behind `s_cam - 28`."""
        need_idx = int(math.ceil((s_cam + horizon) / self.ds)) + 4
        while self._head_idx < need_idx:
            self._append_sector()

        # Trim history strictly behind `s_cam - 34.0` so RAM stays constant forever!
        keep_idx = int(math.floor((s_cam - 34.0) / self.ds))
        drop = keep_idx - self._idx0
        if drop > 24:
            self._pos = self._pos[drop:]
            self._curv = self._curv[drop:]
            self._bank = self._bank[drop:]
            self._vibe = self._vibe[drop:]
            self._idx0 = keep_idx
            self._dirty = True

            s_cut = s_cam - 26.0
            self.sectors = [sp for sp in self.sectors if sp.s1 >= s_cut]
            self.gantries = [g for g in self.gantries if g >= s_cut]
            self.boost_pads = [b for b in self.boost_pads if b[0] >= s_cut]
            self.item_rows = [r for r in self.item_rows if r[0] >= s_cut]
            self.rock_arches = [a for a in self.rock_arches if a >= s_cut]
            self.trees = [tr for tr in self.trees if tr[0] >= s_cut]
            self.signs = [sg for sg in self.signs if sg[0] >= s_cut]
            self.castles = [ca for ca in self.castles if ca[0] >= s_cam - 60.0]

        if self._dirty:
            self._rebuild_arrays()

    def _rebuild_arrays(self) -> None:
        n = len(self._pos)
        pos = np.asarray(self._pos, dtype=np.float64)
        p_prev = np.vstack((pos[:1], pos[:-1]))
        p_next = np.vstack((pos[1:], pos[-1:]))
        diff = (p_next - p_prev).astype(F32)
        # Fix exact endpoints
        if n >= 2:
            diff[0] = (pos[1] - pos[0]).astype(F32)
            diff[-1] = (pos[-1] - pos[-2]).astype(F32)
        fwd = normalize3(diff)
        world_up = np.broadcast_to(np.array([0.0, 1.0, 0.0], F32), (n, 3))
        right_flat = normalize3(np.cross(fwd, world_up))
        up_flat = normalize3(np.cross(right_flat, fwd))

        bank = np.asarray(self._bank, dtype=F32)
        cb = np.cos(bank)[:, None]
        sb = np.sin(bank)[:, None]
        right = normalize3(right_flat * cb + up_flat * sb)
        up = normalize3(np.cross(right, fwd))

        self._pos_arr = pos
        self._fwd_arr = fwd
        self._right_arr = right
        self._up_arr = up
        self._curv_arr = np.asarray(self._curv, dtype=F32)
        self._bank_arr = bank
        self._vibe_code = np.array([self._vibe_to_code(vb) for vb in self._vibe], dtype=U8)
        self._dirty = False

    def sample(self, s: float, origin: np.ndarray | None = None):
        """Return `(pos_f32_or_rel, fwd, right, up, curv, bank)` at arc-length `s`."""
        if self._dirty:
            self._rebuild_arrays()
        n = len(self._pos_arr)
        u = s / self.ds - self._idx0
        u_c = max(0.0, min(float(n - 1) - 1e-5, u))
        i0 = int(u_c)
        i1 = min(n - 1, i0 + 1)
        f = u_c - i0
        inv = 1.0 - f
        pos64 = self._pos_arr[i0] * inv + self._pos_arr[i1] * f
        pos = (pos64 - origin).astype(F32) if origin is not None else pos64.astype(F32)
        f32 = F32(f)
        inv32 = F32(inv)
        fwd = normalize3(self._fwd_arr[i0] * inv32 + self._fwd_arr[i1] * f32)
        right = normalize3(self._right_arr[i0] * inv32 + self._right_arr[i1] * f32)
        up = normalize3(np.cross(right, fwd))
        curv = float(self._curv_arr[i0] * inv32 + self._curv_arr[i1] * f32)
        bank = float(self._bank_arr[i0] * inv32 + self._bank_arr[i1] * f32)
        return pos, fwd, right, up, curv, bank

    def sample_pos64(self, s: float) -> np.ndarray:
        """Exact `float64` world position at `s` (used as per-frame camera-relative origin)."""
        if self._dirty:
            self._rebuild_arrays()
        n = len(self._pos_arr)
        u = max(0.0, min(float(n - 1) - 1e-5, s / self.ds - self._idx0))
        i0 = int(u)
        i1 = min(n - 1, i0 + 1)
        f = u - i0
        return self._pos_arr[i0] * (1.0 - f) + self._pos_arr[i1] * f

    def sample_batch(self, s_arr: np.ndarray, origin: np.ndarray):
        """Vectorized camera-relative spline sampling -> `(pos_f32, fwd, right, up, vibe_code)`."""
        if self._dirty:
            self._rebuild_arrays()
        n = len(self._pos_arr)
        u = np.clip(s_arr / self.ds - self._idx0, 0.0, float(n - 1) - 1e-5)
        i0 = np.floor(u).astype(I32)
        i1 = np.minimum(n - 1, i0 + 1)
        f64 = (u - i0)[:, None]
        pos = ((self._pos_arr[i0] * (1.0 - f64) + self._pos_arr[i1] * f64) - origin[None, :]).astype(F32)
        f32 = f64.astype(F32)
        inv32 = F32(1.0) - f32
        fwd = normalize3(self._fwd_arr[i0] * inv32 + self._fwd_arr[i1] * f32)
        right = normalize3(self._right_arr[i0] * inv32 + self._right_arr[i1] * f32)
        up = normalize3(np.cross(right, fwd))
        vcode = self._vibe_code[i0]
        return pos, fwd, right, up, vcode

    def current_sector_kind(self, s: float) -> str:
        for sp in self.sectors:
            if sp.s0 <= s <= sp.s1:
                return sp.kind
        return "drag_straight"


# ---------------------------------------------------------------------------
# Vectorized Track Ribbon + Curbs + Evolving Flanking Terrain/Beach/Ocean Builder
# ---------------------------------------------------------------------------
_ROAD_OFFSETS = np.array(
    [
        -2.0, 0.0, 1.5, 3.2, 5.0, 7.0, 9.2, 11.6, 14.2, 17.0, 20.0, 23.4,
        27.0, 31.0, 35.4, 40.2, 45.5, 51.4, 57.8, 65.0, 73.0, 82.0, 92.0,
        103.0, 115.0, 128.0, 142.0, 158.0, 175.0,
    ],
    dtype=np.float64,
)


def build_track_mesh(
    track: StreamingTrack,
    s_cam: float,
    origin: np.ndarray,
    t: float,
    fft_bands: np.ndarray,
    energy: float,
    kick_env: float,
):
    """Build batched camera-relative `(verts, tris, colors, mats, emissive)` for visible road & terrain."""
    variant = track.variant
    s_grid = s_cam + _ROAD_OFFSETS
    M = len(s_grid)
    pos, fwd, right, up, vcode = track.sample_batch(s_grid, origin)

    seg_s = 0.5 * (s_grid[:-1] + s_grid[1:])
    tile_idx = np.floor(seg_s / 3.4).astype(I32)
    curb_alt = (np.floor(seg_s / 2.2).astype(I32) & 1) == 0
    dash_on = (np.floor(seg_s / 3.2).astype(I32) & 1) == 0
    seg_vibe = vcode[:-1]

    hw = track.half_w
    cw = track.curb_w
    S = M - 1

    verts_list: list[np.ndarray] = []
    tris_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    mats_list: list[np.ndarray] = []
    em_list: list[np.ndarray] = []
    v_base = 0

    def add_grid(v_grid: np.ndarray, qcols: np.ndarray, qmats: np.ndarray, qem: np.ndarray):
        nonlocal v_base
        K = v_grid.shape[1]
        verts_list.append(v_grid.reshape(-1, 3))
        r_idx = np.arange(M - 1, dtype=I32)[:, None]
        c_idx = np.arange(K - 1, dtype=I32)[None, :]
        p00 = v_base + r_idx * K + c_idx
        p01 = p00 + 1
        p10 = p00 + K
        p11 = p10 + 1
        t0 = np.stack((p00, p01, p11), axis=-1).reshape(-1, 3)
        t1 = np.stack((p00, p11, p10), axis=-1).reshape(-1, 3)
        tris_list.append(np.concatenate((t0, t1), axis=0))
        qc = qcols.reshape(-1, 3)
        qm = qmats.reshape(-1)
        qe = qem.reshape(-1, 3)
        cols_list.append(np.concatenate((qc, qc), axis=0))
        mats_list.append(np.concatenate((qm, qm), axis=0))
        em_list.append(np.concatenate((qe, qe), axis=0))
        v_base += M * K

    if variant == "rainbow_road":
        xs = np.array([-hw - cw, -hw, -0.6 * hw, -0.2 * hw, 0.2 * hw, 0.6 * hw, hw, hw + cw], F32)
        ys = np.array([0.48, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.48], F32)
        v = (pos[:, None, :] + right[:, None, :] * xs[None, :, None] + up[:, None, :] * ys[None, :, None]).astype(F32)

        qcols = np.empty((S, 7, 3), F32)
        qmats = np.full((S, 7), U8(MAT_ROAD), U8)
        qem = np.zeros((S, 7, 3), F32)

        rail_a = hex_rgb("#f5c23b")
        rail_b = hex_rgb("#36d8f5")
        rail_col = np.where(curb_alt[:, None], rail_a, rail_b)
        qcols[:, 0] = rail_col * F32(0.85)
        qcols[:, 6] = rail_col * F32(0.85)
        qmats[:, 0] = U8(MAT_GLOW)
        qmats[:, 6] = U8(MAT_GLOW)
        qem[:, 0] = rail_col * F32(0.30 + 0.18 * kick_env)
        qem[:, 6] = rail_col * F32(0.30 + 0.18 * kick_env)

        fft_len = len(fft_bands) if fft_bands is not None else 0
        for lane in range(5):
            base_c = RAINBOW_LANES[lane]
            nxt_c = RAINBOW_LANES[(lane + 1) % 5]
            wave_spd = np.where(seg_vibe == 1, F32(0.14), F32(0.085))
            wave = (0.5 + 0.5 * np.sin(seg_s * wave_spd - t * 2.2 + lane * 0.85)).astype(F32)
            band_v = float(fft_bands[(lane * 3 + 1) % fft_len]) if fft_len > 0 else 0.35
            tile_sh = np.where(((tile_idx + lane) & 1) == 0, F32(0.92), F32(0.58))
            seam = np.where((tile_idx % 4) == 0, F32(0.76), F32(1.0))
            lc = base_c[None, :] * (F32(0.78) + F32(0.22) * wave[:, None]) + nxt_c[None, :] * (F32(0.22) * (F32(1.0) - wave[:, None]))
            lc = lc * (tile_sh * seam)[:, None]
            qcols[:, lane + 1] = np.clip(lc * F32(0.72), F32(0.0), F32(1.0))
            qem[:, lane + 1] = lc * F32(0.14 + 0.16 * band_v + 0.08 * energy)

        add_grid(v, qcols, qmats, qem)

        # Distant elevated scenic Rainbow Sky-Ribbon arching gracefully across the cosmos off to one side!
        # (Non-looping procedural sky bridge that evolves gently with world distance s_cam)
        arc_side = F32(1.0 if (int(s_cam // 260) % 2 == 0) else -1.0)
        u_sky = np.linspace(0.0, 1.0, 16, dtype=F32)
        p_mid, f_mid, r_mid, _, _ = track.sample(s_cam + 110.0, origin)[:5]
        sky_c = (
            p_mid[None, :]
            + f_mid[None, :] * (u_sky * F32(95.0) - F32(15.0))[:, None]
            + r_mid[None, :] * (arc_side * (F32(34.0) + F32(28.0) * np.sin(u_sky * F32(math.pi))))[:, None]
            + np.array([0.0, 1.0, 0.0], F32)[None, :] * (F32(14.0) + F32(16.0) * np.sin(u_sky * F32(math.pi) - F32(0.2)))[:, None]
        )
        fx = np.array([-3.6, 0.0, 3.6], F32)
        fv = (sky_c[:, None, :] + r_mid[None, None, :] * fx[None, :, None]).astype(F32)
        Mf, Kf = len(u_sky), 3
        verts_list.append(fv.reshape(-1, 3))
        rf = np.arange(Mf - 1, dtype=I32)[:, None]
        cf = np.arange(Kf - 1, dtype=I32)[None, :]
        p00 = v_base + rf * Kf + cf
        t0 = np.stack((p00, p00 + 1, p00 + Kf + 1), axis=-1).reshape(-1, 3)
        t1 = np.stack((p00, p00 + Kf + 1, p00 + Kf), axis=-1).reshape(-1, 3)
        tris_list.append(np.concatenate((t0, t1), axis=0))
        nf_q = (Mf - 1) * (Kf - 1)
        f_hue = np.array([RAINBOW_LANES[(i + int(s_cam * 0.1)) % 5] * F32(0.70) for i in range(nf_q)], F32)
        cols_list.append(np.concatenate((f_hue, f_hue), axis=0))
        mats_list.append(np.full(nf_q * 2, U8(MAT_GLOW), U8))
        em_list.append(np.concatenate((f_hue * F32(0.45), f_hue * F32(0.45)), axis=0))
        v_base += Mf * Kf

    elif variant == "koopa_coast":
        # Procedurally adapts between right-bay, left-bay, and BOTH-SIDES turquoise ocean causeway!
        # Cross-section stays compact (±21 units << min turn radius ~38 units -> zero fold artifacts!)
        xs = np.array(
            [-21.0, -11.5, -hw - cw, -hw, -0.34, 0.34, hw, hw + cw, 8.8, 12.2, 22.0],
            F32,
        )
        K = len(xs)
        v = (pos[:, None, :] + right[:, None, :] * xs[None, :, None]).astype(F32)
        sea_y_rel = F32(-origin[1])  # world sea level y=0.0 in camera-relative coords!
        wave_y = sea_y_rel + (0.10 * np.sin(s_grid * 0.32 + t * 2.8)).astype(F32)
        dune = (1.5 + 1.0 * np.sin(s_grid * 0.08) + 0.65 * np.cos(s_grid * 0.17)).astype(F32)

        # Node-level vibe masks: 0=bay_right, 1=bay_left, 2=ocean_causeway
        left_sea = (vcode == 1) | (vcode == 2)
        right_sea = (vcode == 0) | (vcode == 2)

        # Left flank heights (cliffs/dunes vs beach->ocean!)
        v[:, 0, 1] = np.where(left_sea, wave_y, pos[:, 1] + F32(1.7) + dune)
        v[:, 1, 1] = np.where(left_sea, np.minimum(pos[:, 1] - F32(0.85), sea_y_rel + F32(0.42)), pos[:, 1] + F32(0.25) + dune * F32(0.25))
        v[:, 2, 1] = pos[:, 1] + F32(0.04)
        v[:, 7, 1] = pos[:, 1] + F32(0.04)
        # Right flank heights (beach->ocean vs cliffs/dunes!)
        v[:, 8, 1] = np.where(right_sea, np.minimum(pos[:, 1] - F32(0.85), sea_y_rel + F32(0.42)), pos[:, 1] + F32(0.25) + dune * F32(0.25))
        v[:, 9, 1] = np.where(right_sea, wave_y, pos[:, 1] + F32(1.2) + dune * F32(0.65))
        v[:, 10, 1] = np.where(right_sea, wave_y, pos[:, 1] + F32(1.9) + dune)

        qcols = np.empty((S, K - 1, 3), F32)
        qmats = np.full((S, K - 1), U8(MAT_TERRAIN), U8)
        qem = np.zeros((S, K - 1, 3), F32)

        cliff_a, cliff_b = hex_rgb("#c26b42"), hex_rgb("#ad5935")
        sand_a, sand_b = hex_rgb("#ebc278"), hex_rgb("#dfb162")
        road_a, road_b = hex_rgb("#c9a56e"), hex_rgb("#ba945d")
        curb_r, curb_w = hex_rgb("#e53238"), hex_rgb("#fff5e6")
        dash_c = hex_rgb("#fff7d8")
        surf_c = hex_rgb("#d0f6ff")
        sea_a, sea_b = hex_rgb("#14a2ba"), hex_rgb("#0d7e9e")

        alt = ((tile_idx & 1) == 0)[:, None]
        foam_w = (0.5 + 0.5 * np.sin(seg_s * 0.36 - t * 3.4))[:, None].astype(F32)
        glint = (0.5 + 0.5 * np.sin(seg_s * 0.45 + t * 3.6))[:, None].astype(F32)
        surf_col = sea_a * (F32(0.50) - F32(0.32) * foam_w) + surf_c * (F32(0.50) + F32(0.32) * foam_w)
        sea_col = sea_a * (F32(0.65) + F32(0.35) * glint) + sea_b * (F32(0.35) * (F32(1.0) - glint))
        sea_em = np.array([0.14, 0.14, 0.08], F32) * glint

        l_sea_q = ((seg_vibe == 1) | (seg_vibe == 2))[:, None]
        r_sea_q = ((seg_vibe == 0) | (seg_vibe == 2))[:, None]

        # Left strips (0: outer cliff or ocean, 1: beach/surf)
        qcols[:, 0] = np.where(l_sea_q, sea_col, np.where(alt, cliff_a, cliff_b))
        qmats[:, 0] = np.where(l_sea_q[:, 0], U8(MAT_WATER), U8(MAT_TERRAIN))
        qem[:, 0] = np.where(l_sea_q, sea_em, F32(0.0))
        qcols[:, 1] = np.where(l_sea_q, surf_col, np.where(alt, sand_a, sand_b))
        qmats[:, 1] = np.where(l_sea_q[:, 0], U8(MAT_WATER), U8(MAT_TERRAIN))

        # Curbs & Coastal Road
        cc = np.where(curb_alt[:, None], curb_r, curb_w)
        qcols[:, 2] = cc
        qcols[:, 6] = cc
        qmats[:, 2] = U8(MAT_ROAD)
        qmats[:, 6] = U8(MAT_ROAD)
        rc = np.where(alt, road_a, road_b)
        qcols[:, 3] = rc
        qcols[:, 5] = rc
        qcols[:, 4] = np.where(dash_on[:, None], dash_c, rc)
        qmats[:, 3:6] = U8(MAT_ROAD)

        # Right strips (7: sandy shoulder, 8: foaming surf or sand, 9: glittering ocean or cliff)
        qcols[:, 7] = np.where(alt, sand_a, sand_b)
        qcols[:, 8] = np.where(r_sea_q, surf_col, np.where(alt, sand_a, sand_b))
        qmats[:, 8] = np.where(r_sea_q[:, 0], U8(MAT_WATER), U8(MAT_TERRAIN))
        qcols[:, 9] = np.where(r_sea_q, sea_col, np.where(alt, cliff_a, cliff_b))
        qmats[:, 9] = np.where(r_sea_q[:, 0], U8(MAT_WATER), U8(MAT_TERRAIN))
        qem[:, 9] = np.where(r_sea_q, sea_em, F32(0.0))

        add_grid(v, qcols, qmats, qem)

    else:
        # "royal_raceway": lush emerald meadow verges + crisp slate tarmac + red/white curbs!
        xs = np.array([-19.0, -11.2, -hw - cw, -hw, -0.34, 0.34, hw, hw + cw, 11.2, 19.0], F32)
        ys = np.array([1.2, 0.28, 0.04, 0.0, 0.0, 0.0, 0.0, 0.04, 0.28, 1.2], F32)
        K = len(xs)
        v = (pos[:, None, :] + right[:, None, :] * xs[None, :, None] + up[:, None, :] * ys[None, :, None]).astype(F32)
        hill_l = (1.1 * np.sin(s_grid * 0.07 + 0.4) + 0.6 * np.cos(s_grid * 0.14)).astype(F32)
        hill_r = (1.1 * np.cos(s_grid * 0.065 - 0.5) + 0.6 * np.sin(s_grid * 0.13)).astype(F32)
        v[:, 0, 1] += hill_l
        v[:, 1, 1] += hill_l * F32(0.25)
        v[:, 8, 1] += hill_r * F32(0.25)
        v[:, 9, 1] += hill_r

        qcols = np.empty((S, K - 1, 3), F32)
        qmats = np.full((S, K - 1), U8(MAT_TERRAIN), U8)
        qem = np.zeros((S, K - 1, 3), F32)

        grass_far_a, grass_far_b = hex_rgb("#278c3e"), hex_rgb("#207834")
        grass_a, grass_b = hex_rgb("#3ab24c"), hex_rgb("#2fa040")
        road_a, road_b = hex_rgb("#383f4e"), hex_rgb("#2f3542")
        curb_r, curb_w = hex_rgb("#ee3238"), hex_rgb("#f7f9fc")
        dash_c = hex_rgb("#fffaf0")

        alt = ((tile_idx & 1) == 0)[:, None]
        qcols[:, 0] = np.where(alt, grass_far_a, grass_far_b)
        qcols[:, 1] = np.where(alt, grass_a, grass_b)
        cc = np.where(curb_alt[:, None], curb_r, curb_w)
        qcols[:, 2] = cc
        qcols[:, 6] = cc
        qmats[:, 2] = U8(MAT_ROAD)
        qmats[:, 6] = U8(MAT_ROAD)
        rc = np.where(alt, road_a, road_b)
        qcols[:, 3] = rc
        qcols[:, 5] = rc
        qcols[:, 4] = np.where(dash_on[:, None], dash_c, rc)
        qmats[:, 3:6] = U8(MAT_ROAD)
        qcols[:, 7] = np.where(alt, grass_a, grass_b)
        qcols[:, 8] = np.where(alt, grass_far_a, grass_far_b)

        add_grid(v, qcols, qmats, qem)

    return (
        np.concatenate(verts_list, axis=0),
        np.concatenate(tris_list, axis=0),
        np.concatenate(cols_list, axis=0),
        np.concatenate(mats_list, axis=0),
        np.concatenate(em_list, axis=0),
    )


# ---------------------------------------------------------------------------
# 3D Kart Mesh Builder (Local +Z nose forward, +Y up, +X = -right_of_travel)
# ---------------------------------------------------------------------------
def _make_box_tris(x0, x1, y0, y1, z0, z1):
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        F32,
    )
    t = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [3, 7, 6], [3, 6, 2],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [0, 4, 7], [0, 7, 3],
        ],
        I32,
    )
    return v, t


def _make_taper_box(xb0, xb1, xf0, xf1, yb0, yb1, yf0, yf1, z0, z1):
    v = np.array(
        [
            [xb0, yb0, z0], [xb1, yb0, z0], [xb1, yb1, z0], [xb0, yb1, z0],
            [xf0, yf0, z1], [xf1, yf0, z1], [xf1, yf1, z1], [xf0, yf1, z1],
        ],
        F32,
    )
    t = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [3, 7, 6], [3, 6, 2],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [0, 4, 7], [0, 7, 3],
        ],
        I32,
    )
    return v, t


def build_kart_template(style: str):
    """Precompute local-space `(verts, tris, colors, mats, emissive)` for a companion's 3D kart."""
    verts_l: list[np.ndarray] = []
    tris_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    mats_l: list[np.ndarray] = []
    em_l: list[np.ndarray] = []
    vb = 0

    def add_part(v, t, col, mat=MAT_METAL, em_scale=0.0):
        nonlocal vb
        verts_l.append(v)
        tris_l.append(t + vb)
        nt = len(t)
        c = np.broadcast_to(v3(col).reshape(1, 3), (nt, 3)).copy()
        cols_l.append(c)
        mats_l.append(np.full(nt, U8(mat), U8))
        em_l.append(c * F32(em_scale))
        vb += len(v)

    dark_tire = hex_rgb("#181a22")
    chrome = hex_rgb("#d8e2f0")
    seat_dark = hex_rgb("#262834")

    if style == "gemma":
        body_main = hex_rgb("#58c6ff")
        body_white = hex_rgb("#f5f9ff")
        rim_col = hex_rgb("#4ce0ff")
        add_part(*_make_taper_box(-0.68, 0.68, -0.36, 0.36, 0.24, 0.66, 0.24, 0.52, -0.32, 1.32), body_white)
        add_part(*_make_taper_box(-0.88, -0.50, -0.68, -0.40, 0.24, 0.58, 0.24, 0.50, -0.86, 0.74), body_main)
        add_part(*_make_taper_box(0.50, 0.88, 0.40, 0.68, 0.24, 0.58, 0.24, 0.50, -0.86, 0.74), body_main)
        add_part(*_make_box_tris(-0.66, 0.66, 0.26, 0.72, -1.12, -0.28), body_main)
        add_part(*_make_box_tris(-0.46, 0.46, 0.56, 0.94, -0.64, -0.38), seat_dark)
        for i in range(4):
            sx0 = -0.52 + i * 0.26
            add_part(*_make_box_tris(sx0, sx0 + 0.26, 0.70, 0.80, -1.10, -0.62), GEMMA_STRIPE[i], MAT_GLOW, em_scale=0.28)
            add_part(*_make_box_tris(sx0, sx0 + 0.26, 0.94, 1.07, -1.20, -0.94), GEMMA_STRIPE[i], MAT_GLOW, em_scale=0.30)
        add_part(*_make_box_tris(-0.50, -0.38, 0.66, 0.96, -1.10, -0.96), body_white)
        add_part(*_make_box_tris(0.38, 0.50, 0.66, 0.96, -1.10, -0.96), body_white)
        add_part(*_make_box_tris(-0.60, 0.60, 0.24, 0.38, 1.26, 1.42), body_main)
        add_part(*_make_taper_box(-0.36, -0.18, -0.32, -0.18, 0.54, 0.74, 0.46, 0.62, -1.38, -0.94), chrome)
        add_part(*_make_taper_box(0.18, 0.36, 0.18, 0.32, 0.54, 0.74, 0.46, 0.62, -1.38, -0.94), chrome)
        for sx in (-1.0, 1.0):
            add_part(*_make_box_tris(sx * 0.84 - 0.21, sx * 0.84 + 0.21, 0.04, 0.68, -1.00, -0.36), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 1.04 - 0.03, sx * 1.04 + 0.03, 0.18, 0.54, -0.82, -0.54), rim_col, MAT_GLOW, em_scale=0.22)
            add_part(*_make_box_tris(sx * 0.70 - 0.15, sx * 0.70 + 0.15, 0.04, 0.54, 0.48, 0.98), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 0.84 - 0.03, sx * 0.84 + 0.03, 0.16, 0.42, 0.60, 0.86), rim_col, MAT_GLOW, em_scale=0.22)

    elif style == "neon":
        body_dark = hex_rgb("#1c1a3a")
        body_mid = hex_rgb("#353268")
        cyan = hex_rgb("#26e8ff")
        pink = hex_rgb("#ff4dd2")
        add_part(*_make_taper_box(-0.72, 0.72, -0.28, 0.28, 0.24, 0.64, 0.28, 0.48, -0.36, 1.46), body_dark)
        add_part(*_make_taper_box(-0.92, -0.48, -0.64, -0.34, 0.26, 0.60, 0.28, 0.48, -1.00, 0.84), body_mid)
        add_part(*_make_taper_box(0.48, 0.92, 0.34, 0.64, 0.26, 0.60, 0.28, 0.48, -1.00, 0.84), body_mid)
        add_part(*_make_box_tris(-0.68, 0.68, 0.26, 0.74, -1.20, -0.32), body_dark)
        add_part(*_make_box_tris(-0.44, 0.44, 0.56, 0.96, -0.64, -0.38), body_mid)
        add_part(*_make_box_tris(-0.98, -0.86, 0.34, 0.54, -1.08, 0.80), cyan, MAT_GLOW, em_scale=0.65)
        add_part(*_make_box_tris(0.86, 0.98, 0.34, 0.54, -1.08, 0.80), pink, MAT_GLOW, em_scale=0.65)
        add_part(*_make_box_tris(-0.80, -0.64, 0.64, 1.10, -1.22, -0.80), cyan, MAT_GLOW, em_scale=0.58)
        add_part(*_make_box_tris(0.64, 0.80, 0.64, 1.10, -1.22, -0.80), pink, MAT_GLOW, em_scale=0.58)
        add_part(*_make_box_tris(-0.70, 0.70, 0.92, 1.04, -1.22, -0.98), body_mid)
        add_part(*_make_box_tris(-0.46, -0.14, 0.38, 0.64, -1.32, -1.12), cyan, MAT_GLOW, em_scale=0.72)
        add_part(*_make_box_tris(0.14, 0.46, 0.38, 0.64, -1.32, -1.12), pink, MAT_GLOW, em_scale=0.72)
        for sx, acol in ((-1.0, cyan), (1.0, pink)):
            add_part(*_make_box_tris(sx * 0.84 - 0.19, sx * 0.84 + 0.19, 0.08, 0.58, -1.00, -0.40), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 0.84 - 0.16, sx * 0.84 + 0.16, 0.06, 0.16, -0.92, -0.48), acol, MAT_GLOW, em_scale=0.65)
            add_part(*_make_box_tris(sx * 0.70 - 0.14, sx * 0.70 + 0.14, 0.08, 0.48, 0.50, 0.98), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 0.70 - 0.11, sx * 0.70 + 0.11, 0.06, 0.15, 0.56, 0.92), acol, MAT_GLOW, em_scale=0.65)

    else:
        terra = hex_rgb("#d97757")
        terra_hi = hex_rgb("#ec9a74")
        ivory = hex_rgb("#f7ede4")
        bronze = hex_rgb("#9e4a34")
        add_part(*_make_taper_box(-0.68, 0.68, -0.34, 0.34, 0.24, 0.68, 0.26, 0.56, -0.36, 1.42), terra)
        add_part(*_make_taper_box(-0.24, 0.24, -0.16, 0.16, 0.66, 0.74, 0.54, 0.62, -0.34, 1.36), ivory)
        add_part(*_make_box_tris(-0.36, 0.36, 0.26, 0.56, 1.34, 1.48), ivory)
        add_part(*_make_taper_box(-0.86, -0.48, -0.66, -0.38, 0.24, 0.58, 0.26, 0.50, -0.88, 0.74), terra_hi)
        add_part(*_make_taper_box(0.48, 0.86, 0.38, 0.66, 0.24, 0.58, 0.26, 0.50, -0.88, 0.74), terra_hi)
        add_part(*_make_taper_box(-0.52, 0.52, -0.68, 0.68, 0.28, 0.78, 0.26, 0.70, -1.26, -0.30), terra)
        add_part(*_make_box_tris(-0.42, 0.42, 0.56, 0.88, -0.62, -0.36), ivory)
        add_part(*_make_box_tris(-0.62, 0.62, 0.80, 0.92, -1.20, -0.96), bronze)
        # Cute front kart steering wheel post so Claude's stick arms clearly grip his wheel!
        add_part(*_make_box_tris(-0.20, 0.20, 0.66, 0.84, 0.34, 0.46), seat_dark, MAT_CHAR)
        add_part(*_make_taper_box(-0.38, -0.20, -0.34, -0.20, 0.44, 0.62, 0.42, 0.58, -1.44, -0.92), chrome)
        add_part(*_make_taper_box(0.20, 0.38, 0.20, 0.34, 0.44, 0.62, 0.42, 0.58, -1.44, -0.92), chrome)
        for sx in (-1.0, 1.0):
            add_part(*_make_box_tris(sx * 0.84 - 0.20, sx * 0.84 + 0.20, 0.04, 0.68, -1.00, -0.36), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 1.03 - 0.03, sx * 1.03 + 0.03, 0.18, 0.54, -0.82, -0.54), ivory, MAT_METAL)
            add_part(*_make_box_tris(sx * 0.72 - 0.15, sx * 0.72 + 0.15, 0.04, 0.56, 0.48, 0.98), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 0.86 - 0.03, sx * 0.86 + 0.03, 0.16, 0.44, 0.60, 0.86), ivory, MAT_METAL)

    return (
        np.concatenate(verts_l, axis=0),
        np.concatenate(tris_l, axis=0),
        np.concatenate(cols_l, axis=0),
        np.concatenate(mats_l, axis=0),
        np.concatenate(em_l, axis=0),
    )


# ---------------------------------------------------------------------------
# Iconic MK64 Track Landmarks (Gantry, Boost Pads, ? Item Boxes, Rock Arch, Castle)
# ---------------------------------------------------------------------------
def build_gantry_mesh(pos: np.ndarray, fwd: np.ndarray, right: np.ndarray, up: np.ndarray, half_w: float, variant: str, t: float):
    """Build checkered Start/Finish overhead gantry arch with waving pennants."""
    verts_l, tris_l, cols_l, mats_l, em_l = [], [], [], [], []
    vb = 0
    R = np.stack((-right, up, fwd), axis=1).astype(F32)  # det=+1

    def add_box(x0, x1, y0, y1, z0, z1, col, mat=MAT_METAL, em=0.0):
        nonlocal vb
        lv, lt = _make_box_tris(x0, x1, y0, y1, z0, z1)
        verts_l.append((lv @ R.T) + pos)
        tris_l.append(lt + vb)
        c = np.broadcast_to(v3(col).reshape(1, 3), (len(lt), 3)).copy()
        cols_l.append(c)
        mats_l.append(np.full(len(lt), U8(mat), U8))
        em_l.append(c * F32(em))
        vb += len(lv)

    pw = half_w + 1.05
    pillar_h = 6.2
    pillar_col = hex_rgb("#f0c240") if variant == "rainbow_road" else hex_rgb("#e8eef8")
    accent_col = hex_rgb("#38e4ff") if variant == "rainbow_road" else hex_rgb("#ee3838")
    em_pillar = 0.25 if variant == "rainbow_road" else 0.05

    add_box(-pw - 0.55, -pw + 0.35, -0.3, pillar_h, -0.45, 0.45, pillar_col, MAT_METAL, em_pillar)
    add_box(pw - 0.35, pw + 0.55, -0.3, pillar_h, -0.45, 0.45, pillar_col, MAT_METAL, em_pillar)
    add_box(-pw - 0.65, -pw + 0.45, pillar_h, pillar_h + 0.65, -0.52, 0.52, accent_col, MAT_GLOW, 0.45)
    add_box(pw - 0.45, pw + 0.65, pillar_h, pillar_h + 0.65, -0.52, 0.52, accent_col, MAT_GLOW, 0.45)

    n_chk = 10
    span = pw * 2.0
    dx = span / n_chk
    chk_w = hex_rgb("#f2f6ff")
    chk_k = hex_rgb("#181a24")
    for i in range(n_chk):
        x0 = -pw + i * dx
        x1 = x0 + dx
        for row in range(2):
            y0 = 4.65 + row * 0.62
            is_white = ((i + row) & 1) == 0
            c = chk_w if is_white else chk_k
            add_box(x0, x1, y0, y0 + 0.62, -0.32, 0.32, c, MAT_METAL, 0.14 if is_white else 0.0)

    add_box(-pw, pw, 5.90, 6.18, -0.36, 0.36, accent_col, MAT_GLOW, 0.50)

    pennant_cols = (hex_rgb("#ff4066"), hex_rgb("#ffd640"), hex_rgb("#38e8ff"), hex_rgb("#48e878"))
    for i in range(6):
        px = -pw + 1.2 + i * (span - 2.4) / 5.0
        flutter = 0.28 * math.sin(t * 7.5 + i * 1.1)
        lv = np.array(
            [
                [px - 0.42, 4.65, 0.0],
                [px + 0.42, 4.65, 0.0],
                [px + flutter, 3.65, 0.22 * math.cos(t * 6.0 + i)],
            ],
            F32,
        )
        verts_l.append((lv @ R.T) + pos)
        tris_l.append(np.array([[vb, vb + 1, vb + 2], [vb, vb + 2, vb + 1]], I32))
        pc = pennant_cols[i % 4]
        cols_l.append(np.stack((pc, pc), axis=0))
        mats_l.append(np.full(2, U8(MAT_GLOW), U8))
        em_l.append(np.stack((pc * F32(0.28), pc * F32(0.28)), axis=0))
        vb += 3

    return (
        np.concatenate(verts_l, axis=0),
        np.concatenate(tris_l, axis=0),
        np.concatenate(cols_l, axis=0),
        np.concatenate(mats_l, axis=0),
        np.concatenate(em_l, axis=0),
    )


def build_rock_arch_mesh(pos: np.ndarray, fwd: np.ndarray, right: np.ndarray, up: np.ndarray, half_w: float):
    """Build dramatic Koopa Troopa Beach 3D sandstone rock arch spanning right over the track."""
    R = np.stack((-right, up, fwd), axis=1).astype(F32)
    verts_l, tris_l, cols_l, mats_l, em_l = [], [], [], [], []
    vb = 0

    rock_a = hex_rgb("#c9734a")
    rock_b = hex_rgb("#a85838")
    moss_c = hex_rgb("#48b84e")

    def add_seg(x0, x1, y0, y1, z0, z1, col, mat=MAT_TERRAIN):
        nonlocal vb
        lv, lt = _make_box_tris(x0, x1, y0, y1, z0, z1)
        verts_l.append((lv @ R.T) + pos)
        tris_l.append(lt + vb)
        c = np.broadcast_to(v3(col).reshape(1, 3), (len(lt), 3)).copy()
        cols_l.append(c)
        mats_l.append(np.full(len(lt), U8(mat), U8))
        em_l.append(np.zeros_like(c))
        vb += len(lv)

    pw = half_w + 1.4
    add_seg(-pw - 3.6, -pw + 0.4, -2.5, 6.2, -2.4, 2.4, rock_a)
    add_seg(pw - 0.4, pw + 3.6, -2.5, 5.8, -2.2, 2.2, rock_b)
    add_seg(-pw - 2.6, -2.4, 5.4, 8.6, -2.1, 2.1, rock_b)
    add_seg(2.4, pw + 2.6, 5.2, 8.4, -2.1, 2.1, rock_a)
    add_seg(-3.6, 3.6, 6.6, 9.6, -2.2, 2.2, rock_a)
    add_seg(-5.2, 5.2, 9.2, 10.0, -1.9, 1.9, moss_c, MAT_FOLIAGE)

    return (
        np.concatenate(verts_l, axis=0),
        np.concatenate(tris_l, axis=0),
        np.concatenate(cols_l, axis=0),
        np.concatenate(mats_l, axis=0),
        np.concatenate(em_l, axis=0),
    )


def build_castle_mesh(center: np.ndarray, scale: float = 1.0):
    """Build nostalgic N64 Royal Raceway fairytale princess castle on the hill."""
    verts_l, tris_l, cols_l, mats_l, em_l = [], [], [], [], []
    vb = 0

    wall = hex_rgb("#f5efe6")
    wall_sh = hex_rgb("#dfd4c4")
    roof_red = hex_rgb("#e03848")
    roof_blue = hex_rgb("#3678e8")
    gold = hex_rgb("#ffcf44")
    win = hex_rgb("#78c8ff")
    sc = F32(scale)
    cen = v3(center)

    def add_box(x0, x1, y0, y1, z0, z1, col, mat=MAT_METAL, em=0.0):
        nonlocal vb
        lv, lt = _make_box_tris(x0, x1, y0, y1, z0, z1)
        verts_l.append(lv * sc + cen)
        tris_l.append(lt + vb)
        c = np.broadcast_to(v3(col).reshape(1, 3), (len(lt), 3)).copy()
        cols_l.append(c)
        mats_l.append(np.full(len(lt), U8(mat), U8))
        em_l.append(c * F32(em))
        vb += len(lv)

    def add_spire(cx, y0, cz, r, h, col):
        nonlocal vb
        n = 6
        pts = [[cx, y0 + h, cz]]
        for k in range(n):
            a = k * math.tau / n
            pts.append([cx + r * math.cos(a), y0, cz + r * math.sin(a)])
        lv = np.array(pts, F32)
        lt = np.array([[0, 1 + ((k + 1) % n), 1 + k] for k in range(n)], I32)
        verts_l.append(lv * sc + cen)
        tris_l.append(lt + vb)
        c = np.broadcast_to(v3(col).reshape(1, 3), (len(lt), 3)).copy()
        cols_l.append(c)
        mats_l.append(np.full(len(lt), U8(MAT_METAL), U8))
        em_l.append(c * F32(0.10))
        vb += len(lv)

    add_box(-11.0, 11.0, -4.0, 9.5, -7.5, 7.5, wall)
    add_box(-6.2, 6.2, 9.5, 17.0, -5.2, 5.2, wall_sh)
    add_spire(0.0, 17.0, 0.0, 5.8, 13.0, roof_red)
    add_box(-0.7, 0.7, 29.0, 32.5, -0.7, 0.7, gold, MAT_GLOW, 0.45)
    for sx in (-10.5, 10.5):
        for sz in (-7.0, 7.0):
            add_box(sx - 2.8, sx + 2.8, -4.0, 14.0, sz - 2.8, sz + 2.8, wall)
            add_spire(sx, 14.0, sz, 3.8, 8.5, roof_blue if (sx * sz > 0) else roof_red)
    add_box(-2.4, 2.4, 10.6, 14.8, 5.1, 5.6, win, MAT_GLOW, 0.40)
    add_box(-2.4, 2.4, 10.6, 14.8, -5.6, -5.1, win, MAT_GLOW, 0.40)

    return (
        np.concatenate(verts_l, axis=0),
        np.concatenate(tris_l, axis=0),
        np.concatenate(cols_l, axis=0),
        np.concatenate(mats_l, axis=0),
        np.concatenate(em_l, axis=0),
    )


def build_boost_pad_mesh(pos: np.ndarray, fwd: np.ndarray, right: np.ndarray, up: np.ndarray, lat: float, w: float, length: float, t: float, beat_phase: float):
    """Build glowing animated chevron Turbo Boost Pad flush on the track surface."""
    R = np.stack((-right, up, fwd), axis=1).astype(F32)
    base = pos + right * F32(lat) + up * F32(0.07)

    verts_l, tris_l, cols_l, mats_l, em_l = [], [], [], [], []
    vb = 0
    for k in range(3):
        z0 = -0.45 * length + k * (0.32 * length)
        z1 = z0 + 0.17 * length
        ztip = z1 + 0.16 * length
        hw = w * 0.5
        lv = np.array(
            [
                [-hw, 0.0, z0],
                [0.0, 0.0, z0 + 0.16 * length],
                [hw, 0.0, z0],
                [hw, 0.0, z1],
                [0.0, 0.0, ztip],
                [-hw, 0.0, z1],
            ],
            F32,
        )
        lt = np.array([[0, 4, 1], [0, 5, 4], [1, 3, 2], [1, 4, 3]], I32)
        verts_l.append((lv @ R.T) + base)
        tris_l.append(lt + vb)
        phase = (t * 2.2 - k * 0.28 + beat_phase * 0.5) % 1.0
        col = _hsv_rgb((0.10 + 0.46 * phase) % 1.0, 0.92, 0.92)
        pulse = F32(0.55 + 0.30 * math.sin(t * 10.0 - k * 1.4))
        c = np.broadcast_to(col.reshape(1, 3), (4, 3)).copy()
        cols_l.append(c)
        mats_l.append(np.full(4, U8(MAT_GLOW), U8))
        em_l.append(c * pulse)
        vb += 6

    return (
        np.concatenate(verts_l, axis=0),
        np.concatenate(tris_l, axis=0),
        np.concatenate(cols_l, axis=0),
        np.concatenate(mats_l, axis=0),
        np.concatenate(em_l, axis=0),
    )


def build_item_box_mesh(center: np.ndarray, t: float, phase: float):
    """Build compact hovering rotating iridescent MK64 `?` Item Box."""
    ay = t * 2.3 + phase
    ax = 0.62 + 0.14 * math.sin(t * 2.8 + phase)
    cy, sy = math.cos(ay), math.sin(ay)
    cx, sx = math.cos(ax), math.sin(ax)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], F32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], F32)
    R = (Ry @ Rx).astype(F32)

    s = 0.36
    lv, lt = _make_box_tris(-s, s, -s, s, -s, s)
    wv = (lv @ R.T) + center
    cols = np.empty((12, 3), F32)
    for f in range(6):
        c = _hsv_rgb((t * 0.35 + phase * 0.2 + f / 6.0) % 1.0, 0.85, 0.88)
        cols[f * 2] = c
        cols[f * 2 + 1] = c
    mats = np.full(12, U8(MAT_GLOW), U8)
    em = cols * F32(0.45)
    return wv, lt, cols, mats, em


# ---------------------------------------------------------------------------
# Rainbow Road Giant Neon Constellations
# ---------------------------------------------------------------------------
def build_constellations():
    out = []

    def project_patch(pts_2d, az_deg: float, el_deg: float, scale: float):
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        fwd = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], F32)
        right = normalize3(np.cross(fwd, np.array([0.0, 1.0, 0.0], F32)))
        up = normalize3(np.cross(right, fwd))
        dirs = [normalize3(fwd + right * F32(u * scale) + up * F32(v * scale)) for u, v in pts_2d]
        return np.array(dirs, F32)

    star_pts = [((1.0 if k % 2 == 0 else 0.44) * math.cos(k * math.tau / 10.0 + math.pi * 0.5),
                 (1.0 if k % 2 == 0 else 0.44) * math.sin(k * math.tau / 10.0 + math.pi * 0.5)) for k in range(10)]
    star_edges = [(k, (k + 1) % 10) for k in range(10)]

    note_pts = [(-0.55, -0.55), (-0.30, -0.70), (-0.15, -0.45), (-0.15, 0.55),
                (0.65, 0.72), (0.65, -0.25), (0.45, -0.45), (0.28, -0.25)]
    note_edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 5)]

    crown_pts = [(-0.68, -0.35), (-0.52, 0.48), (-0.16, 0.06), (0.0, 0.68),
                 (0.16, 0.06), (0.52, 0.48), (0.68, -0.35)]
    crown_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0)]

    cl_pts = [(0.0, 0.0)] + [(0.92 * math.cos(k * math.tau / 7.0 + 0.35), 0.92 * math.sin(k * math.tau / 7.0 + 0.35)) for k in range(7)]
    cl_edges = [(0, k + 1) for k in range(7)]

    specs = (
        (star_pts, star_edges, 342.0, 15.5, 0.125, hex_rgb("#ffe266")),
        (note_pts, note_edges, 52.0, 16.5, 0.125, hex_rgb("#68eaff")),
        (crown_pts, crown_edges, 128.0, 15.5, 0.125, hex_rgb("#ff68dc")),
        (cl_pts, cl_edges, 198.0, 16.5, 0.120, hex_rgb("#ff9d6e")),
        (star_pts, star_edges, 268.0, 15.5, 0.125, hex_rgb("#ffe266")),
    )
    for pts, edges, az, el, sc, col in specs:
        d = project_patch(pts, az, el, sc)
        out.append((d[[a for a, _ in edges]], d[[b for _, b in edges]], d, col))

    return out
