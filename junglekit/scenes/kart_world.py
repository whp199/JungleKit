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
    MAT_WOOD,
    hex_rgb,
    normalize3,
    v3,
)


# ---------------------------------------------------------------------------
# Precomputed color palettes, HSV LUTs & static geometry templates
# ---------------------------------------------------------------------------
def _hsv_rgb_scalar(h: float, s: float, v: float) -> tuple[float, float, float]:
    h = (h % 1.0) * 6.0
    i = int(h)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    if i == 0:
        return (v, t, p)
    if i == 1:
        return (q, v, p)
    if i == 2:
        return (p, v, t)
    if i == 3:
        return (p, q, v)
    if i == 4:
        return (t, p, v)
    return (v, p, q)


def _hsv_rgb(h: float, s: float, v: float) -> np.ndarray:
    return np.array(_hsv_rgb_scalar(h, s, v), F32)


# 256-entry HSV LUTs for instant O(1) animated boost pad & item box hues
_HSV_LUT_BOOST = np.array([_hsv_rgb_scalar(i / 256.0, 0.92, 0.95) for i in range(256)], F32)
_HSV_LUT_ITEM = np.array([_hsv_rgb_scalar(i / 256.0, 0.85, 0.90) for i in range(256)], F32)

# 5 rich jewel-tone MK64 Rainbow Road lane hues (saturated, zero white blowout!)
RAINBOW_LANES = np.array(
    [
        hex_rgb("#e0245e"),  # ruby crimson
        hex_rgb("#eb8418"),  # amber gold
        hex_rgb("#1ec268"),  # emerald
        hex_rgb("#16a4ea"),  # electric cerulean
        hex_rgb("#9038e8"),  # cosmic violet
    ],
    F32,
)
_RAINBOW_NEXT = np.roll(RAINBOW_LANES, -1, axis=0)
_RAINBOW_LANE_IDX = np.arange(5, dtype=I32)
_RAINBOW_LANE_PHASE = (_RAINBOW_LANE_IDX.astype(F32) * F32(0.85))[None, :]
_RAINBOW_FFT_IDX = np.array([(lane * 3 + 1) for lane in range(5)], dtype=I32)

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

# Precomputed track & scenery color constants (zero per-frame hex_rgb parsing!)
_COL_RAIL_A = hex_rgb("#f8ca42")
_COL_RAIL_B = hex_rgb("#36e2ff")

_COL_CLIFF_A = hex_rgb("#c86e42")
_COL_CLIFF_B = hex_rgb("#ae5834")
_COL_SAND_A = hex_rgb("#efc67c")
_COL_SAND_B = hex_rgb("#e2b464")
_COL_KOOPA_ROAD_A = hex_rgb("#cda870")
_COL_KOOPA_ROAD_B = hex_rgb("#bc965e")
_COL_CURB_R = hex_rgb("#eb3238")
_COL_CURB_W = hex_rgb("#fff6ea")
_COL_KOOPA_DASH = hex_rgb("#fff8dc")
_COL_SURF_C = hex_rgb("#dcf8ff")
_COL_SEA_A = hex_rgb("#14aac4")
_COL_SEA_B = hex_rgb("#0c7c9e")
_COL_SEA_EM = np.array([0.16, 0.14, 0.08], F32)

_COL_GRASS_FAR_A = hex_rgb("#289240")
_COL_GRASS_FAR_B = hex_rgb("#207c36")
_COL_GRASS_A = hex_rgb("#3eb850")
_COL_GRASS_B = hex_rgb("#31a442")
_COL_ROYAL_ROAD_A = hex_rgb("#3a4252")
_COL_ROYAL_ROAD_B = hex_rgb("#303746")
_COL_ROYAL_GROOVE = hex_rgb("#2a303e")
_COL_ROYAL_CURB_R = hex_rgb("#f0343a")
_COL_ROYAL_CURB_W = hex_rgb("#f8fafe")
_COL_ROYAL_DASH = hex_rgb("#fffaf2")

_COL_PENNANTS = np.array(
    [
        hex_rgb("#ff4066"),
        hex_rgb("#ffd640"),
        hex_rgb("#38e8ff"),
        hex_rgb("#48e878"),
    ],
    F32,
)

_WORLD_UP = np.array([0.0, 1.0, 0.0], F32)


def _fast_norm3(x: float, y: float, z: float) -> tuple[float, float, float]:
    n = math.sqrt(x * x + y * y + z * z)
    if n > 1e-7:
        inv = 1.0 / n
        return (x * inv, y * inv, z * inv)
    return (0.0, 0.0, 0.0)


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
        self._lsea_arr: np.ndarray = np.zeros((0,), F32)
        self._rsea_arr: np.ndarray = np.zeros((0,), F32)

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
        if self._head_psi > 0.65:
            turn_sign = 1
        elif self._head_psi < -0.65:
            turn_sign = -1
        else:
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
            if kind in ("drag_straight", "hill_straight", "scenic_bridge"):
                c = 0.0
            elif kind == "s_chicane":
                env = math.sin(math.pi * u)
                c = peak_c * math.sin(math.tau * u) * (0.45 + 0.55 * env)
            else:
                c = peak_c * (math.sin(math.pi * u) ** 0.65)

            self._head_psi -= c * self.ds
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

        if is_straight and s1 >= self._next_gantry_s:
            gs = max(s0 + 18.0, min(s1 - 18.0, self._next_gantry_s))
            self.gantries.append(gs)
            self._next_gantry_s = gs + float(self._rng.uniform(240.0, 340.0))

        while self._next_boost_s < s1 - 10.0:
            bs = max(s0 + 12.0, self._next_boost_s)
            if is_straight and float(self._rng.random()) < 0.55:
                self.boost_pads.append((bs, -2.05, 1.75, 5.8))
                self.boost_pads.append((bs, 2.05, 1.75, 5.8))
            else:
                lat = (-2.0, 0.0, 2.0)[int(self._rng.integers(0, 3))]
                self.boost_pads.append((bs, lat, 1.80, 5.6))
            self._next_boost_s = bs + float(self._rng.uniform(44.0, 74.0))

        while self._next_item_s < s1 - 12.0:
            is_s = max(s0 + 14.0, self._next_item_s)
            lats = (-3.0, -1.0, 1.0, 3.0) if (is_straight and float(self._rng.random()) < 0.5) else (-2.8, 0.0, 2.8)
            self.item_rows.append((is_s, lats))
            self._next_item_s = is_s + float(self._rng.uniform(76.0, 118.0))

        if self.variant == "koopa_coast" and (is_straight or kind in ("sweep_left", "sweep_right")):
            if float(self._rng.random()) < (0.75 if is_straight else 0.40):
                self.rock_arches.append(0.5 * (s0 + s1) + float(self._rng.uniform(-16.0, 16.0)))

        if not is_straight and abs(peak_c) > 0.011:
            n_signs = max(3, int((s1 - s0) / 18.0))
            for k in range(1, n_signs):
                ss = s0 + (s1 - s0) * (k / n_signs)
                ni = int(round(ss / self.ds)) - self._idx0
                if 0 <= ni < len(self._curv):
                    ck = self._curv[ni]
                    if abs(ck) > 0.008:
                        outer = -1.0 if ck > 0.0 else 1.0
                        self.signs.append((ss, outer * (self.half_w + self.curb_w + 1.1), 1 if ck > 0.0 else -1))

        if self.variant == "koopa_coast":
            step = 11.5 if vibe != "ocean_causeway" else 18.0
            scur = s0 + float(self._rng.uniform(2.0, 6.0))
            while scur < s1 - 2.0:
                if vibe == "ocean_causeway":
                    side = -1.0 if float(self._rng.random()) < 0.5 else 1.0
                    lat = side * float(self._rng.uniform(7.2, 8.6))
                elif vibe == "bay_right":
                    side = -1.0 if float(self._rng.random()) < 0.55 else 1.0
                    lat = side * (float(self._rng.uniform(7.6, 13.5)) if side < 0 else float(self._rng.uniform(7.1, 8.8)))
                else:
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

            if vibe == "castle_ridge" or (is_straight and float(self._rng.random()) < 0.45):
                c_s = 0.5 * (s0 + s1) + 28.0
                ni = min(len(self._pos) - 1, max(0, int(round(c_s / self.ds)) - self._idx0))
                p_ref = self._pos[ni]
                n_prev = max(0, ni - 1)
                n_next = min(len(self._pos) - 1, ni + 1)
                fwd_est = normalize3((self._pos[n_next] - self._pos[n_prev]).astype(F32))
                right_est = normalize3(np.cross(fwd_est, _WORLD_UP))
                c_side = 1.0 if (len(self.castles) % 2 == 0) else -1.0
                c_pos = p_ref + right_est.astype(np.float64) * (c_side * float(self._rng.uniform(28.0, 40.0))) + np.array([0.0, 2.5, 0.0], np.float64)
                self.castles.append((c_s, c_pos, float(self._rng.uniform(0.68, 0.88))))

    def ensure_ahead(self, s_cam: float, horizon: float = 210.0) -> None:
        """Stream new procedural sectors ahead of `s_cam + horizon` and prune old history behind `s_cam - 28`."""
        need_idx = int(math.ceil((s_cam + horizon) / self.ds)) + 4
        while self._head_idx < need_idx:
            self._append_sector()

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
        if n >= 2:
            diff[0] = (pos[1] - pos[0]).astype(F32)
            diff[-1] = (pos[-1] - pos[-2]).astype(F32)
        fwd = normalize3(diff)
        world_up = np.broadcast_to(_WORLD_UP, (n, 3))
        right_flat = normalize3(np.cross(fwd, world_up))
        up_flat = normalize3(np.cross(right_flat, fwd))

        bank = np.asarray(self._bank, dtype=F32)
        cb = np.cos(bank)[:, None]
        sb = np.sin(bank)[:, None]
        right = normalize3(right_flat * cb + up_flat * sb)
        up = normalize3(np.cross(right, fwd))

        vcode = np.array([self._vibe_to_code(vb) for vb in self._vibe], dtype=U8)
        # Smooth left/right ocean transition weights over 7 nodes (~14 units) so Koopa Coast
        # transitions organically from sandstone cliffs to beaches to ocean causeways with zero seam!
        lsea = ((vcode == 1) | (vcode == 2)).astype(F32)
        rsea = ((vcode == 0) | (vcode == 2)).astype(F32)
        if n >= 7:
            k = np.array([0.08, 0.14, 0.18, 0.20, 0.18, 0.14, 0.08], F32)
            lsea = np.convolve(np.pad(lsea, 3, mode="edge"), k, mode="valid").astype(F32)
            rsea = np.convolve(np.pad(rsea, 3, mode="edge"), k, mode="valid").astype(F32)

        self._pos_arr = pos
        self._fwd_arr = fwd
        self._right_arr = right
        self._up_arr = up
        self._curv_arr = np.asarray(self._curv, dtype=F32)
        self._bank_arr = bank
        self._vibe_code = vcode
        self._lsea_arr = lsea
        self._rsea_arr = rsea
        self._dirty = False

    def sample(self, s: float, origin: np.ndarray | None = None):
        """Fast scalar-optimized spline sample -> `(pos_f32_or_rel, fwd, right, up, curv, bank)`."""
        if self._dirty:
            self._rebuild_arrays()
        pa = self._pos_arr
        n = len(pa)
        u = s / self.ds - self._idx0
        if u <= 0.0:
            i0 = 0
            i1 = 1 if n > 1 else 0
            f = 0.0
        elif u >= n - 1:
            i0 = n - 1
            i1 = n - 1
            f = 0.0
        else:
            i0 = int(u)
            i1 = i0 + 1
            f = u - i0
        inv = 1.0 - f

        p0, p1 = pa[i0], pa[i1]
        px = float(p0[0]) * inv + float(p1[0]) * f
        py = float(p0[1]) * inv + float(p1[1]) * f
        pz = float(p0[2]) * inv + float(p1[2]) * f
        if origin is not None:
            px -= float(origin[0])
            py -= float(origin[1])
            pz -= float(origin[2])
        pos = np.array([px, py, pz], F32)

        fa = self._fwd_arr
        ra = self._right_arr
        f0, f1 = fa[i0], fa[i1]
        r0, r1 = ra[i0], ra[i1]
        fx, fy, fz = _fast_norm3(
            float(f0[0]) * inv + float(f1[0]) * f,
            float(f0[1]) * inv + float(f1[1]) * f,
            float(f0[2]) * inv + float(f1[2]) * f,
        )
        rx, ry, rz = _fast_norm3(
            float(r0[0]) * inv + float(r1[0]) * f,
            float(r0[1]) * inv + float(r1[1]) * f,
            float(r0[2]) * inv + float(r1[2]) * f,
        )
        # up = normalize(cross(right, fwd))
        ux, uy, uz = _fast_norm3(
            ry * fz - rz * fy,
            rz * fx - rx * fz,
            rx * fy - ry * fx,
        )
        fwd = np.array([fx, fy, fz], F32)
        right = np.array([rx, ry, rz], F32)
        up = np.array([ux, uy, uz], F32)
        curv = float(self._curv_arr[i0]) * inv + float(self._curv_arr[i1]) * f
        bank = float(self._bank_arr[i0]) * inv + float(self._bank_arr[i1]) * f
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

    def sample_sea_weights(self, s_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized smoothed left/right ocean blend weights for Koopa Coast."""
        if self._dirty:
            self._rebuild_arrays()
        n = len(self._lsea_arr)
        u = np.clip(s_arr / self.ds - self._idx0, 0.0, float(n - 1) - 1e-5)
        i0 = np.floor(u).astype(I32)
        i1 = np.minimum(n - 1, i0 + 1)
        f = (u - i0).astype(F32)
        inv = F32(1.0) - f
        return (
            self._lsea_arr[i0] * inv + self._lsea_arr[i1] * f,
            self._rsea_arr[i0] * inv + self._rsea_arr[i1] * f,
        )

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

# Precomputed grid triangle index topology cache keyed by (M, K)
_GRID_TRIS_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _grid_tris(M: int, K: int) -> np.ndarray:
    key = (M, K)
    arr = _GRID_TRIS_CACHE.get(key)
    if arr is None:
        r_idx = np.arange(M - 1, dtype=I32)[:, None]
        c_idx = np.arange(K - 1, dtype=I32)[None, :]
        p00 = r_idx * K + c_idx
        p01 = p00 + 1
        p10 = p00 + K
        p11 = p10 + 1
        t0 = np.stack((p00, p01, p11), axis=-1).reshape(-1, 3)
        t1 = np.stack((p00, p11, p10), axis=-1).reshape(-1, 3)
        arr = np.concatenate((t0, t1), axis=0)
        _GRID_TRIS_CACHE[key] = arr
    return arr


# Precomputed cross-section coordinate profiles (for default half_w=5.4, curb_w=0.85)
_HW_DEF = 5.4
_CW_DEF = 0.85
_RR_XS = np.array([-_HW_DEF - _CW_DEF, -_HW_DEF, -0.6 * _HW_DEF, -0.2 * _HW_DEF, 0.2 * _HW_DEF, 0.6 * _HW_DEF, _HW_DEF, _HW_DEF + _CW_DEF], F32)
_RR_YS = np.array([0.48, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.48], F32)
# Koopa Coast: symmetric sandy shoulder on BOTH sides + outer beach/surf/ocean or cliff!
_KC_XS = np.array([-21.5, -12.2, -8.5, -_HW_DEF - _CW_DEF, -_HW_DEF, -0.34, 0.34, _HW_DEF, _HW_DEF + _CW_DEF, 8.5, 12.2, 21.5], F32)
_RY_XS = np.array([-19.5, -11.2, -_HW_DEF - _CW_DEF, -_HW_DEF, -2.5, -0.34, 0.34, 2.5, _HW_DEF, _HW_DEF + _CW_DEF, 11.2, 19.5], F32)
_RY_YS = np.array([1.25, 0.28, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.28, 1.25], F32)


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
    S = M - 1

    if variant == "rainbow_road":
        xs = _RR_XS
        ys = _RR_YS
        K = len(xs)
        v = (pos[:, None, :] + right[:, None, :] * xs[None, :, None] + up[:, None, :] * ys[None, :, None]).astype(F32)

        qcols = np.empty((S, 7, 3), F32)
        qmats = np.full((S, 7), U8(MAT_ROAD), U8)
        qem = np.zeros((S, 7, 3), F32)

        # Animated luminous golden/cyan starlight side rails with pulsing energy wave
        rail_col = np.where(curb_alt[:, None], _COL_RAIL_A, _COL_RAIL_B)
        rail_sh = (0.82 + 0.18 * np.sin(seg_s * 0.28 - t * 5.0)).astype(F32)[:, None]
        qcols[:, 0] = rail_col * (F32(0.86) * rail_sh)
        qcols[:, 6] = rail_col * (F32(0.86) * rail_sh)
        qmats[:, 0] = U8(MAT_GLOW)
        qmats[:, 6] = U8(MAT_GLOW)
        rail_em = rail_col * (F32(0.32 + 0.22 * kick_env) * rail_sh)
        qem[:, 0] = rail_em
        qem[:, 6] = rail_em

        # Fully vectorized 5-lane translucent iridescent glass tile deck!
        fft_len = len(fft_bands) if fft_bands is not None else 0
        if fft_len > 0:
            band_v = np.asarray(fft_bands[_RAINBOW_FFT_IDX % fft_len], F32)
        else:
            band_v = np.full(5, F32(0.35), F32)

        wave_spd = np.where(seg_vibe == 1, F32(0.14), F32(0.085))[:, None]
        seg_s32 = seg_s.astype(F32)[:, None]
        wave = F32(0.5) + F32(0.5) * np.sin(seg_s32 * wave_spd - F32(t * 2.5) + _RAINBOW_LANE_PHASE)
        # Sparkling forward-gliding starlight sheen wave down the glass deck
        glint = np.power(np.maximum(F32(0.0), np.sin(seg_s32 * F32(0.16) - F32(t * 4.4) + _RAINBOW_LANE_PHASE * F32(0.6))), F32(4.0))

        tile_sh = np.where(((tile_idx[:, None] + _RAINBOW_LANE_IDX[None, :]) & 1) == 0, F32(0.95), F32(0.62))
        seam = np.where((tile_idx % 4) == 0, F32(0.76), F32(1.0))[:, None]
        shade = (tile_sh * seam)[..., None]

        lc = RAINBOW_LANES[None, :, :] * (F32(0.78) + F32(0.22) * wave[..., None]) + _RAINBOW_NEXT[None, :, :] * (F32(0.22) * (F32(1.0) - wave[..., None]))
        lc = lc * shade
        qcols[:, 1:6] = np.clip(lc * F32(0.74) + glint[..., None] * F32(0.14), F32(0.0), F32(1.0))
        em_gain = (F32(0.16 + 0.08 * energy) + F32(0.18) * band_v)[None, :, None]
        qem[:, 1:6] = lc * em_gain + glint[..., None] * F32(0.18 + 0.14 * kick_env)

        tris = _grid_tris(M, K)
        qc = qcols.reshape(-1, 3)
        qm = qmats.reshape(-1)
        qe = qem.reshape(-1, 3)
        return (
            v.reshape(-1, 3),
            tris,
            np.concatenate((qc, qc), axis=0),
            np.concatenate((qm, qm), axis=0),
            np.concatenate((qe, qe), axis=0),
        )

    if variant == "koopa_coast":
        # Smoothly blended coastal cliffs, golden sandy beaches, foaming surf & glittering ocean!
        xs = _KC_XS
        K = len(xs)
        v = (pos[:, None, :] + right[:, None, :] * xs[None, :, None]).astype(F32)
        sea_y_rel = F32(-origin[1])
        wave_y = sea_y_rel + (0.11 * np.sin(s_grid * 0.32 + t * 2.8)).astype(F32)
        dune = (1.55 + 1.05 * np.sin(s_grid * 0.08) + 0.65 * np.cos(s_grid * 0.17)).astype(F32)

        lsea_n, rsea_n = track.sample_sea_weights(s_grid)
        beach_y = np.minimum(pos[:, 1] - F32(0.72), sea_y_rel + F32(0.45))

        # Left flank heights smoothly interpolated between sandstone cliff & sandy beach -> ocean
        v[:, 0, 1] = (pos[:, 1] + F32(1.9) + dune) * (F32(1.0) - lsea_n) + wave_y * lsea_n
        v[:, 1, 1] = (pos[:, 1] + F32(1.1) + dune * F32(0.55)) * (F32(1.0) - lsea_n) + wave_y * lsea_n
        v[:, 2, 1] = (pos[:, 1] + F32(0.24) + dune * F32(0.20)) * (F32(1.0) - lsea_n) + beach_y * lsea_n
        v[:, 3, 1] = pos[:, 1] + F32(0.04)
        v[:, 8, 1] = pos[:, 1] + F32(0.04)
        # Right flank heights smoothly interpolated between sandstone cliff & sandy beach -> ocean
        v[:, 9, 1] = (pos[:, 1] + F32(0.24) + dune * F32(0.20)) * (F32(1.0) - rsea_n) + beach_y * rsea_n
        v[:, 10, 1] = (pos[:, 1] + F32(1.1) + dune * F32(0.55)) * (F32(1.0) - rsea_n) + wave_y * rsea_n
        v[:, 11, 1] = (pos[:, 1] + F32(1.9) + dune) * (F32(1.0) - rsea_n) + wave_y * rsea_n

        qcols = np.empty((S, K - 1, 3), F32)
        qmats = np.full((S, K - 1), U8(MAT_TERRAIN), U8)
        qem = np.zeros((S, K - 1, 3), F32)

        alt = ((tile_idx & 1) == 0)[:, None]
        foam_w = (0.5 + 0.5 * np.sin(seg_s * 0.36 - t * 3.6))[:, None].astype(F32)
        glint = (0.5 + 0.5 * np.sin(seg_s * 0.45 + t * 3.8))[:, None].astype(F32)
        surf_col = _COL_SEA_A * (F32(0.58) - F32(0.28) * foam_w) + _COL_SURF_C * (F32(0.42) + F32(0.28) * foam_w)
        sea_col = _COL_SEA_A * (F32(0.65) + F32(0.35) * glint) + _COL_SEA_B * (F32(0.35) * (F32(1.0) - glint))
        sea_em = _COL_SEA_EM[None, :] * glint

        cliff_col = np.where(alt, _COL_CLIFF_A, _COL_CLIFF_B)
        sand_col = np.where(alt, _COL_SAND_A, _COL_SAND_B)

        # Segment-level smooth coastal weights
        l_w = (0.5 * (lsea_n[:-1] + lsea_n[1:]))[:, None]
        r_w = (0.5 * (rsea_n[:-1] + rsea_n[1:]))[:, None]
        l_is_water = l_w[:, 0] > F32(0.5)
        r_is_water = r_w[:, 0] > F32(0.5)

        # Left strips (0: outer cliff/ocean, 1: surf/sand, 2: warm sandy shoulder next to curb)
        qcols[:, 0] = cliff_col * (F32(1.0) - l_w) + sea_col * l_w
        qmats[:, 0] = np.where(l_is_water, U8(MAT_WATER), U8(MAT_TERRAIN))
        qem[:, 0] = sea_em * l_w
        qcols[:, 1] = sand_col * (F32(1.0) - l_w) + surf_col * l_w
        qmats[:, 1] = np.where(l_is_water, U8(MAT_WATER), U8(MAT_TERRAIN))
        qcols[:, 2] = sand_col

        # Curbs & Coastal Road (strips 3..7)
        cc = np.where(curb_alt[:, None], _COL_CURB_R, _COL_CURB_W)
        qcols[:, 3] = cc
        qcols[:, 7] = cc
        qmats[:, 3] = U8(MAT_ROAD)
        qmats[:, 7] = U8(MAT_ROAD)
        rc = np.where(alt, _COL_KOOPA_ROAD_A, _COL_KOOPA_ROAD_B)
        qcols[:, 4] = rc
        qcols[:, 6] = rc
        qcols[:, 5] = np.where(dash_on[:, None], _COL_KOOPA_DASH, rc)
        qmats[:, 4:7] = U8(MAT_ROAD)

        # Right strips (8: warm sandy shoulder next to curb, 9: surf/sand, 10: ocean/cliff)
        qcols[:, 8] = sand_col
        qcols[:, 9] = sand_col * (F32(1.0) - r_w) + surf_col * r_w
        qmats[:, 9] = np.where(r_is_water, U8(MAT_WATER), U8(MAT_TERRAIN))
        qcols[:, 10] = cliff_col * (F32(1.0) - r_w) + sea_col * r_w
        qmats[:, 10] = np.where(r_is_water, U8(MAT_WATER), U8(MAT_TERRAIN))
        qem[:, 10] = sea_em * r_w

        tris = _grid_tris(M, K)
        qc = qcols.reshape(-1, 3)
        qm = qmats.reshape(-1)
        qe = qem.reshape(-1, 3)
        return (
            v.reshape(-1, 3),
            tris,
            np.concatenate((qc, qc), axis=0),
            np.concatenate((qm, qm), axis=0),
            np.concatenate((qe, qe), axis=0),
        )

    # "royal_raceway": lush sunlit emerald meadow + crisp racing-line slate tarmac + red/white curbs!
    xs = _RY_XS
    ys = _RY_YS
    K = len(xs)
    v = (pos[:, None, :] + right[:, None, :] * xs[None, :, None] + up[:, None, :] * ys[None, :, None]).astype(F32)
    hill_l = (1.15 * np.sin(s_grid * 0.07 + 0.4) + 0.62 * np.cos(s_grid * 0.14)).astype(F32)
    hill_r = (1.15 * np.cos(s_grid * 0.065 - 0.5) + 0.62 * np.sin(s_grid * 0.13)).astype(F32)
    v[:, 0, 1] += hill_l
    v[:, 1, 1] += hill_l * F32(0.25)
    v[:, 10, 1] += hill_r * F32(0.25)
    v[:, 11, 1] += hill_r

    qcols = np.empty((S, K - 1, 3), F32)
    qmats = np.full((S, K - 1), U8(MAT_TERRAIN), U8)
    qem = np.zeros((S, K - 1, 3), F32)

    alt = ((tile_idx & 1) == 0)[:, None]
    qcols[:, 0] = np.where(alt, _COL_GRASS_FAR_A, _COL_GRASS_FAR_B)
    qcols[:, 1] = np.where(alt, _COL_GRASS_A, _COL_GRASS_B)
    cc = np.where(curb_alt[:, None], _COL_ROYAL_CURB_R, _COL_ROYAL_CURB_W)
    qcols[:, 2] = cc
    qcols[:, 8] = cc
    qmats[:, 2] = U8(MAT_ROAD)
    qmats[:, 8] = U8(MAT_ROAD)
    rc = np.where(alt, _COL_ROYAL_ROAD_A, _COL_ROYAL_ROAD_B)
    rc_in = np.where(alt, _COL_ROYAL_ROAD_B, _COL_ROYAL_GROOVE)
    qcols[:, 3] = rc
    qcols[:, 4] = rc_in
    qcols[:, 5] = np.where(dash_on[:, None], _COL_ROYAL_DASH, rc)
    qcols[:, 6] = rc_in
    qcols[:, 7] = rc
    qmats[:, 3:8] = U8(MAT_ROAD)
    qcols[:, 9] = np.where(alt, _COL_GRASS_A, _COL_GRASS_B)
    qcols[:, 10] = np.where(alt, _COL_GRASS_FAR_A, _COL_GRASS_FAR_B)

    tris = _grid_tris(M, K)
    qc = qcols.reshape(-1, 3)
    qm = qmats.reshape(-1)
    qe = qem.reshape(-1, 3)
    return (
        v.reshape(-1, 3),
        tris,
        np.concatenate((qc, qc), axis=0),
        np.concatenate((qm, qm), axis=0),
        np.concatenate((qe, qe), axis=0),
    )


# ---------------------------------------------------------------------------
# 3D Kart Mesh Builder (Local +Z nose forward, +Y up, +X = -right_of_travel)
# ---------------------------------------------------------------------------
_BOX_TRIS_STATIC = np.array(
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


def _make_box_tris(x0, x1, y0, y1, z0, z1):
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        F32,
    )
    return v, _BOX_TRIS_STATIC


def _make_taper_box(xb0, xb1, xf0, xf1, yb0, yb1, yf0, yf1, z0, z1):
    v = np.array(
        [
            [xb0, yb0, z0], [xb1, yb0, z0], [xb1, yb1, z0], [xb0, yb1, z0],
            [xf0, yf0, z1], [xf1, yf0, z1], [xf1, yf1, z1], [xf0, yf1, z1],
        ],
        F32,
    )
    return v, _BOX_TRIS_STATIC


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
    chrome = hex_rgb("#dce6f4")
    seat_dark = hex_rgb("#262834")
    tail_red = hex_rgb("#ff3048")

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
            add_part(*_make_box_tris(sx0, sx0 + 0.26, 0.70, 0.80, -1.10, -0.62), GEMMA_STRIPE[i], MAT_GLOW, em_scale=0.32)
            add_part(*_make_box_tris(sx0, sx0 + 0.26, 0.94, 1.07, -1.20, -0.94), GEMMA_STRIPE[i], MAT_GLOW, em_scale=0.35)
        add_part(*_make_box_tris(-0.50, -0.38, 0.66, 0.96, -1.10, -0.96), body_white)
        add_part(*_make_box_tris(0.38, 0.50, 0.66, 0.96, -1.10, -0.96), body_white)
        add_part(*_make_box_tris(-0.60, 0.60, 0.24, 0.38, 1.26, 1.42), body_main)
        # Rear luminous tail-light bar
        add_part(*_make_box_tris(-0.56, 0.56, 0.34, 0.44, -1.17, -1.11), tail_red, MAT_GLOW, em_scale=0.65)
        add_part(*_make_taper_box(-0.36, -0.18, -0.32, -0.18, 0.54, 0.74, 0.46, 0.62, -1.38, -0.94), chrome)
        add_part(*_make_taper_box(0.18, 0.36, 0.18, 0.32, 0.54, 0.74, 0.46, 0.62, -1.38, -0.94), chrome)
        for sx in (-1.0, 1.0):
            add_part(*_make_box_tris(sx * 0.84 - 0.21, sx * 0.84 + 0.21, 0.04, 0.68, -1.00, -0.36), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 1.04 - 0.03, sx * 1.04 + 0.03, 0.18, 0.54, -0.82, -0.54), rim_col, MAT_GLOW, em_scale=0.28)
            add_part(*_make_box_tris(sx * 0.70 - 0.15, sx * 0.70 + 0.15, 0.04, 0.54, 0.48, 0.98), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 0.84 - 0.03, sx * 0.84 + 0.03, 0.16, 0.42, 0.60, 0.86), rim_col, MAT_GLOW, em_scale=0.28)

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
        add_part(*_make_box_tris(-0.98, -0.86, 0.34, 0.54, -1.08, 0.80), cyan, MAT_GLOW, em_scale=0.68)
        add_part(*_make_box_tris(0.86, 0.98, 0.34, 0.54, -1.08, 0.80), pink, MAT_GLOW, em_scale=0.68)
        add_part(*_make_box_tris(-0.80, -0.64, 0.64, 1.10, -1.22, -0.80), cyan, MAT_GLOW, em_scale=0.62)
        add_part(*_make_box_tris(0.64, 0.80, 0.64, 1.10, -1.22, -0.80), pink, MAT_GLOW, em_scale=0.62)
        add_part(*_make_box_tris(-0.70, 0.70, 0.92, 1.04, -1.22, -0.98), body_mid)
        add_part(*_make_box_tris(-0.46, -0.14, 0.38, 0.64, -1.32, -1.12), cyan, MAT_GLOW, em_scale=0.78)
        add_part(*_make_box_tris(0.14, 0.46, 0.38, 0.64, -1.32, -1.12), pink, MAT_GLOW, em_scale=0.78)
        for sx, acol in ((-1.0, cyan), (1.0, pink)):
            add_part(*_make_box_tris(sx * 0.84 - 0.19, sx * 0.84 + 0.19, 0.08, 0.58, -1.00, -0.40), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 0.84 - 0.16, sx * 0.84 + 0.16, 0.06, 0.16, -0.92, -0.48), acol, MAT_GLOW, em_scale=0.68)
            add_part(*_make_box_tris(sx * 0.70 - 0.14, sx * 0.70 + 0.14, 0.08, 0.48, 0.50, 0.98), dark_tire, MAT_CHAR)
            add_part(*_make_box_tris(sx * 0.70 - 0.11, sx * 0.70 + 0.11, 0.06, 0.15, 0.56, 0.92), acol, MAT_GLOW, em_scale=0.68)

    else:
        terra = hex_rgb("#d97757")
        terra_hi = hex_rgb("#ec9a74")
        ivory = hex_rgb("#f7ede4")
        bronze = hex_rgb("#9e4a34")
        amber_glow = hex_rgb("#ffb848")
        add_part(*_make_taper_box(-0.68, 0.68, -0.34, 0.34, 0.24, 0.68, 0.26, 0.56, -0.36, 1.42), terra)
        add_part(*_make_taper_box(-0.24, 0.24, -0.16, 0.16, 0.66, 0.74, 0.54, 0.62, -0.34, 1.36), ivory)
        add_part(*_make_box_tris(-0.36, 0.36, 0.26, 0.56, 1.34, 1.48), ivory)
        add_part(*_make_taper_box(-0.86, -0.48, -0.66, -0.38, 0.24, 0.58, 0.26, 0.50, -0.88, 0.74), terra_hi)
        add_part(*_make_taper_box(0.48, 0.86, 0.38, 0.66, 0.24, 0.58, 0.26, 0.50, -0.88, 0.74), terra_hi)
        add_part(*_make_taper_box(-0.52, 0.52, -0.68, 0.68, 0.28, 0.78, 0.26, 0.70, -1.26, -0.30), terra)
        add_part(*_make_box_tris(-0.42, 0.42, 0.56, 0.88, -0.62, -0.36), ivory)
        add_part(*_make_box_tris(-0.62, 0.62, 0.80, 0.92, -1.20, -0.96), bronze)
        # Warm glowing vintage tail-lights
        add_part(*_make_box_tris(-0.50, 0.50, 0.32, 0.42, -1.30, -1.24), amber_glow, MAT_GLOW, em_scale=0.60)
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
# Precomputed Static Landmark Templates (Zero Per-Frame Box Rebuilding!)
# ---------------------------------------------------------------------------
def _pack_mesh_parts(parts):
    verts_l, tris_l, cols_l, mats_l, em_l = [], [], [], [], []
    vb = 0
    for lv, lt, col, mat, em_s in parts:
        verts_l.append(lv)
        tris_l.append(lt + vb)
        nt = len(lt)
        c = np.broadcast_to(v3(col).reshape(1, 3), (nt, 3)).copy()
        cols_l.append(c)
        mats_l.append(np.full(nt, U8(mat), U8))
        em_l.append(c * F32(em_s))
        vb += len(lv)
    return (
        np.concatenate(verts_l, axis=0),
        np.concatenate(tris_l, axis=0),
        np.concatenate(cols_l, axis=0),
        np.concatenate(mats_l, axis=0),
        np.concatenate(em_l, axis=0),
    )


def _precompute_gantry_base(half_w: float, variant: str):
    parts = []
    pw = half_w + 1.05
    pillar_h = 6.2
    pillar_col = hex_rgb("#f4c644") if variant == "rainbow_road" else hex_rgb("#eef2fa")
    accent_col = hex_rgb("#3ce8ff") if variant == "rainbow_road" else hex_rgb("#f03838")
    em_pillar = 0.28 if variant == "rainbow_road" else 0.06

    parts.append((*_make_box_tris(-pw - 0.55, -pw + 0.35, -0.3, pillar_h, -0.45, 0.45), pillar_col, MAT_METAL, em_pillar))
    parts.append((*_make_box_tris(pw - 0.35, pw + 0.55, -0.3, pillar_h, -0.45, 0.45), pillar_col, MAT_METAL, em_pillar))
    parts.append((*_make_box_tris(-pw - 0.65, -pw + 0.45, pillar_h, pillar_h + 0.65, -0.52, 0.52), accent_col, MAT_GLOW, 0.50))
    parts.append((*_make_box_tris(pw - 0.45, pw + 0.65, pillar_h, pillar_h + 0.65, -0.52, 0.52), accent_col, MAT_GLOW, 0.50))

    n_chk = 10
    span = pw * 2.0
    dx = span / n_chk
    chk_w = hex_rgb("#f4f8ff")
    chk_k = hex_rgb("#181a24")
    for i in range(n_chk):
        x0 = -pw + i * dx
        x1 = x0 + dx
        for row in range(2):
            y0 = 4.65 + row * 0.62
            is_white = ((i + row) & 1) == 0
            c = chk_w if is_white else chk_k
            parts.append((*_make_box_tris(x0, x1, y0, y0 + 0.62, -0.32, 0.32), c, MAT_METAL, 0.16 if is_white else 0.0))

    parts.append((*_make_box_tris(-pw, pw, 5.90, 6.20, -0.36, 0.36), accent_col, MAT_GLOW, 0.54))
    return _pack_mesh_parts(parts)


_GANTRY_BASE_CACHE: dict[tuple[float, str], tuple] = {}
_PENNANT_IDX = np.arange(6, dtype=F32)
_PENNANT_TRIS = np.array([[3 * i, 3 * i + 1, 3 * i + 2] for i in range(6)] + [[3 * i, 3 * i + 2, 3 * i + 1] for i in range(6)], I32)
_PENNANT_COLS = np.concatenate((_COL_PENNANTS[np.arange(6) % 4], _COL_PENNANTS[np.arange(6) % 4]), axis=0)
_PENNANT_MATS = np.full(12, U8(MAT_GLOW), U8)
_PENNANT_EM = _PENNANT_COLS * F32(0.32)


def build_gantry_mesh(pos: np.ndarray, fwd: np.ndarray, right: np.ndarray, up: np.ndarray, half_w: float, variant: str, t: float):
    """Build checkered Start/Finish overhead gantry arch with vectorized waving pennants."""
    key = (half_w, variant)
    base = _GANTRY_BASE_CACHE.get(key)
    if base is None:
        base = _precompute_gantry_base(half_w, variant)
        _GANTRY_BASE_CACHE[key] = base
    bv, bt, bc, bm, be = base

    R = np.stack((-right, up, fwd), axis=1).astype(F32)
    pw = half_w + 1.05
    span = pw * 2.0
    px = -pw + 1.2 + _PENNANT_IDX * ((span - 2.4) / 5.0)
    flutter = (0.28 * np.sin(t * 7.5 + _PENNANT_IDX * 1.1)).astype(F32)
    flut_z = (0.22 * np.cos(t * 6.0 + _PENNANT_IDX)).astype(F32)

    pv = np.empty((18, 3), F32)
    pv[0::3, 0] = px - F32(0.42)
    pv[0::3, 1] = F32(4.65)
    pv[0::3, 2] = F32(0.0)
    pv[1::3, 0] = px + F32(0.42)
    pv[1::3, 1] = F32(4.65)
    pv[1::3, 2] = F32(0.0)
    pv[2::3, 0] = px + flutter
    pv[2::3, 1] = F32(3.65)
    pv[2::3, 2] = flut_z

    all_v = np.concatenate((bv, pv), axis=0)
    wv = (all_v @ R.T) + pos
    all_t = np.concatenate((bt, _PENNANT_TRIS + len(bv)), axis=0)
    all_c = np.concatenate((bc, _PENNANT_COLS), axis=0)
    all_m = np.concatenate((bm, _PENNANT_MATS), axis=0)
    all_e = np.concatenate((be, _PENNANT_EM), axis=0)
    return wv, all_t, all_c, all_m, all_e


def _precompute_rock_arch(half_w: float):
    rock_a = hex_rgb("#d2784a")
    rock_b = hex_rgb("#b05c38")
    rock_hi = hex_rgb("#e49862")
    moss_a = hex_rgb("#4cc452")
    moss_b = hex_rgb("#7ce054")
    pw = half_w + 1.4
    parts = [
        (*_make_taper_box(-pw - 4.0, -pw + 0.5, -pw - 3.2, -pw + 0.2, -2.5, 6.2, -2.5, 6.2, -2.6, 2.6), rock_a, MAT_TERRAIN, 0.0),
        (*_make_taper_box(pw - 0.5, pw + 4.0, pw - 0.2, pw + 3.2, -2.5, 5.9, -2.5, 5.9, -2.4, 2.4), rock_b, MAT_TERRAIN, 0.0),
        (*_make_box_tris(-pw - 2.8, -2.2, 5.3, 8.6, -2.2, 2.2), rock_b, MAT_TERRAIN, 0.0),
        (*_make_box_tris(2.2, pw + 2.8, 5.1, 8.4, -2.2, 2.2), rock_a, MAT_TERRAIN, 0.0),
        (*_make_box_tris(-3.8, 3.8, 6.7, 9.7, -2.3, 2.3), rock_hi, MAT_TERRAIN, 0.0),
        (*_make_box_tris(-5.6, 5.6, 9.3, 10.1, -2.0, 2.0), moss_a, MAT_FOLIAGE, 0.0),
        (*_make_box_tris(-3.4, 3.4, 9.9, 10.5, -1.5, 1.5), moss_b, MAT_FOLIAGE, 0.0),
    ]
    return _pack_mesh_parts(parts)


_ROCK_ARCH_CACHE: dict[float, tuple] = {}


def build_rock_arch_mesh(pos: np.ndarray, fwd: np.ndarray, right: np.ndarray, up: np.ndarray, half_w: float):
    """Build dramatic Koopa Troopa Beach 3D sandstone rock arch spanning right over the track."""
    tmpl = _ROCK_ARCH_CACHE.get(half_w)
    if tmpl is None:
        tmpl = _precompute_rock_arch(half_w)
        _ROCK_ARCH_CACHE[half_w] = tmpl
    tv, tt, tc, tm, te = tmpl
    R = np.stack((-right, up, fwd), axis=1).astype(F32)
    return (tv @ R.T) + pos, tt, tc, tm, te


def _precompute_castle_template():
    wall = hex_rgb("#faf2e6")
    wall_sh = hex_rgb("#e4d5c0")
    plinth = hex_rgb("#c8bca8")
    roof_red = hex_rgb("#e83044")
    roof_blue = hex_rgb("#2e74ee")
    gold = hex_rgb("#ffd644")
    win = hex_rgb("#68d0ff")
    flag_pink = hex_rgb("#ff5894")

    parts = []

    def add_spire(cx, y0, cz, r, h, col):
        n = 6
        pts = [[cx, y0 + h, cz]]
        for k in range(n):
            a = k * math.tau / n
            pts.append([cx + r * math.cos(a), y0, cz + r * math.sin(a)])
        lv = np.array(pts, F32)
        lt = np.array([[0, 1 + ((k + 1) % n), 1 + k] for k in range(n)], I32)
        parts.append((lv, lt, col, MAT_METAL, 0.16))

    # Ground plinth & grand castle keep
    parts.append((*_make_box_tris(-12.2, 12.2, -5.0, 0.0, -8.4, 8.4), plinth, MAT_TERRAIN, 0.0))
    parts.append((*_make_box_tris(-11.0, 11.0, 0.0, 10.2, -7.5, 7.5), wall, MAT_METAL, 0.08))
    parts.append((*_make_box_tris(-6.4, 6.4, 10.2, 18.2, -5.4, 5.4), wall_sh, MAT_METAL, 0.08))
    add_spire(0.0, 18.2, 0.0, 6.2, 14.0, roof_red)
    parts.append((*_make_box_tris(-0.8, 0.8, 31.2, 35.0, -0.8, 0.8), gold, MAT_GLOW, 0.55))
    # Fluttering royal pennant at spire peak
    parts.append((*_make_box_tris(0.8, 5.2, 33.0, 34.8, -0.25, 0.25), flag_pink, MAT_GLOW, 0.35))
    for sx in (-10.8, 10.8):
        for sz in (-7.2, 7.2):
            parts.append((*_make_box_tris(sx - 2.9, sx + 2.9, 0.0, 14.8, sz - 2.9, sz + 2.9), wall, MAT_METAL, 0.08))
            add_spire(sx, 14.8, sz, 4.0, 9.2, roof_blue if (sx * sz > 0) else roof_red)
            parts.append((*_make_box_tris(sx - 0.5, sx + 0.5, 23.4, 25.4, sz - 0.5, sz + 0.5), gold, MAT_GLOW, 0.45))
    # Glowing royal stained-glass emblem windows on both sides
    parts.append((*_make_box_tris(-2.8, 2.8, 11.2, 16.0, 5.3, 5.8), win, MAT_GLOW, 0.50))
    parts.append((*_make_box_tris(-2.8, 2.8, 11.2, 16.0, -5.8, -5.3), win, MAT_GLOW, 0.50))
    parts.append((*_make_box_tris(-3.2, 3.2, 1.5, 7.2, 7.4, 7.9), roof_blue, MAT_METAL, 0.14))
    parts.append((*_make_box_tris(-3.2, 3.2, 1.5, 7.2, -7.9, -7.4), roof_blue, MAT_METAL, 0.14))
    return _pack_mesh_parts(parts)


_CASTLE_TMPL = _precompute_castle_template()


def build_castle_mesh(center: np.ndarray, scale: float = 1.0):
    """Instantiate precomputed N64 Royal Raceway fairytale princess castle on the hill."""
    tv, tt, tc, tm, te = _CASTLE_TMPL
    return tv * F32(scale) + v3(center), tt, tc, tm, te


# Precomputed 3-chevron boost pad unit topology (scaled by w, length)
def _precompute_boost_unit():
    vs = []
    ts = []
    for k in range(3):
        z0 = -0.45 + k * 0.32
        z1 = z0 + 0.17
        ztip = z1 + 0.16
        vs.append(
            [
                [-0.5, 0.0, z0],
                [0.0, 0.0, z0 + 0.16],
                [0.5, 0.0, z0],
                [0.5, 0.0, z1],
                [0.0, 0.0, ztip],
                [-0.5, 0.0, z1],
            ]
        )
        b = k * 6
        ts.extend([[b, b + 4, b + 1], [b, b + 5, b + 4], [b + 1, b + 3, b + 2], [b + 1, b + 4, b + 3]])
    return np.array(vs, F32).reshape(-1, 3), np.array(ts, I32), np.full(12, U8(MAT_GLOW), U8)


_BOOST_UNIT_V, _BOOST_TRIS, _BOOST_MATS = _precompute_boost_unit()


def build_boost_pad_mesh(pos: np.ndarray, fwd: np.ndarray, right: np.ndarray, up: np.ndarray, lat: float, w: float, length: float, t: float, beat_phase: float):
    """Build glowing animated chevron Turbo Boost Pad flush on the track surface."""
    R = np.stack((-right, up, fwd), axis=1).astype(F32)
    base = pos + right * F32(lat) + up * F32(0.07)

    lv = _BOOST_UNIT_V.copy()
    lv[:, 0] *= F32(w)
    lv[:, 2] *= F32(length)
    wv = (lv @ R.T) + base

    cols = np.empty((12, 3), F32)
    em = np.empty((12, 3), F32)
    for k in range(3):
        phase = (t * 2.4 - k * 0.28 + beat_phase * 0.5) % 1.0
        col = _HSV_LUT_BOOST[int(((0.10 + 0.48 * phase) % 1.0) * 255.0)]
        pulse = F32(0.62 + 0.34 * math.sin(t * 10.5 - k * 1.4))
        s = slice(k * 4, k * 4 + 4)
        cols[s] = col
        em[s] = col * pulse

    return wv, _BOOST_TRIS, cols, _BOOST_MATS, em


_ITEM_BOX_V, _ITEM_BOX_T = _make_box_tris(-0.38, 0.38, -0.38, 0.38, -0.38, 0.38)
_ITEM_BOX_MATS = np.full(12, U8(MAT_GLOW), U8)
_ITEM_FACE_OFF = np.array([0, 0, 42, 42, 85, 85, 128, 128, 170, 170, 213, 213], I32)


def build_item_box_mesh(center: np.ndarray, t: float, phase: float):
    """Build compact hovering rotating iridescent MK64 `?` Item Box."""
    ay = t * 2.3 + phase
    ax = 0.62 + 0.14 * math.sin(t * 2.8 + phase)
    cy, sy = math.cos(ay), math.sin(ay)
    cx, sx = math.cos(ax), math.sin(ax)
    # Direct Ry @ Rx product (eliminates 2 matrix allocs + matmul)
    R = np.array(
        [
            [cy, sy * sx, sy * cx],
            [0.0, cx, -sx],
            [-sy, cy * sx, cy * cx],
        ],
        F32,
    )
    wv = (_ITEM_BOX_V @ R.T) + center
    h0 = int(((t * 0.36 + phase * 0.2) % 1.0) * 256.0)
    cols = _HSV_LUT_ITEM[(h0 + _ITEM_FACE_OFF) & 255]
    return wv, _ITEM_BOX_T, cols, _ITEM_BOX_MATS, cols * F32(0.50)


# Precomputed 4-sided tapered 3D tree trunk prism (no bottom cap -> 8 verts, 8 tris!)
_TRUNK_BASE_X = np.array([-1.0, 1.0, 1.0, -1.0], F32)
_TRUNK_BASE_Z = np.array([-1.0, -1.0, 1.0, 1.0], F32)
_TRUNK_TRIS = np.array(
    [
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ],
    I32,
)
_TRUNK_MATS = np.full(8, U8(MAT_WOOD), U8)
_TRUNK_EM = np.zeros((8, 3), F32)


def build_trunk_segment_mesh(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, col: np.ndarray):
    """Ultra-fast 4-sided tapered 3D trunk prism (batched into landmark rasterizer instead of draw_capsule_3d!)."""
    v = np.empty((8, 3), F32)
    r0f, r1f = F32(r0), F32(r1)
    v[:4, 0] = p0[0] + _TRUNK_BASE_X * r0f
    v[:4, 1] = p0[1]
    v[:4, 2] = p0[2] + _TRUNK_BASE_Z * r0f
    v[4:, 0] = p1[0] + _TRUNK_BASE_X * r1f
    v[4:, 1] = p1[1]
    v[4:, 2] = p1[2] + _TRUNK_BASE_Z * r1f
    c = np.broadcast_to(col.reshape(1, 3), (8, 3))
    return v, _TRUNK_TRIS, c, _TRUNK_MATS, _TRUNK_EM


# ---------------------------------------------------------------------------
# Rainbow Road Giant Neon Constellations
# ---------------------------------------------------------------------------
def build_constellations():
    out = []

    def project_patch(pts_2d, az_deg: float, el_deg: float, scale: float):
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        fwd = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], F32)
        right = normalize3(np.cross(fwd, _WORLD_UP))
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
