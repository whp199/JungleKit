# SPDX-License-Identifier: AGPL-3.0-or-later
"""Procedural 3D companion characters for JungleKit scenes.

Faithfully builds Gemma-chan (matched to her official front/side/back turnaround
& smug pointing reference art), Neon-chan (refined matching anime proportions),
and Claude (radiant 11-ray terracotta starburst + optional expressive stick body
& drumsticks) in full 3D using analytic Z-buffered ellipsoids and capsules.

Coordinate conventions:
  - `draw_gemma_3d` / `draw_neon_3d`: `pos` is the feet/ground contact point
    (standing height ≈ 1.72 * scale; when `seated=True` or `outfit="kart"`,
    hips rest cleanly near `pos[1] + 0.42 * scale`).
  - `draw_claude_3d`:
    * `stick_body=False` (default): `pos` is Claude's 3D floating starburst
      center (radius ≈ 0.55 * scale).
    * `stick_body=True`: `pos` is Claude's ground/feet contact point (starburst
      head sits atop his stick torso at `y ≈ pos[1] + (1.06 if seated else 1.38) * scale`).
  - `yaw = 0.0` faces `+Z` (toward a camera at `+Z` looking toward the origin).
    `yaw = math.pi` faces `-Z` (seen from behind: snowboarding, karting, DJ POV).
"""

from __future__ import annotations

import functools
import math

import numpy as np

from ._gfx3d import (
    F32,
    I32,
    MAT_CHAR,
    MAT_GLOW,
    Camera3D,
    FrameBuffer3D,
    _compile_point_lights,
    _xyz,
    draw_capsule_3d,
    draw_capsules_batch,
    draw_ellipsoid_3d,
    draw_ellipsoids_batch,
    draw_line_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    v3,
)

# -----------------------------------------------------------------------------
# Exact companion palettes (official reference sheets + TOMLs)
# -----------------------------------------------------------------------------
GEMMA = {
    "accent": hex_rgb("#5ecbff"),
    "accent2": hex_rgb("#ff9ec4"),
    "outline": hex_rgb("#242a3d"),
    "beret": hex_rgb("#26324d"),
    "beret_hi": hex_rgb("#38486b"),
    "navy_dark": hex_rgb("#1c243b"),
    "navy_mid": hex_rgb("#2a3757"),
    "white": hex_rgb("#ffffff"),
    "collar_sh": hex_rgb("#dce4f4"),
    "tights": hex_rgb("#f5f8ff"),
    "tights_sh": hex_rgb("#cdd9ee"),
    "shoe": hex_rgb("#191e2e"),
    "gold": hex_rgb("#f4c430"),
    "pin_r": hex_rgb("#ea4335"),
    "pin_y": hex_rgb("#fbbc05"),
    "pin_g": hex_rgb("#34a853"),
    "pin_b": hex_rgb("#4285f4"),
    "hair": hex_rgb("#48c0ff"),
    "hair_hi": hex_rgb("#a8e8ff"),
    "hair_sh": hex_rgb("#2486e0"),
    "skin": hex_rgb("#fff3ec"),
    "skin_sh": hex_rgb("#f0d3c6"),
    "blush": hex_rgb("#ffa9b8"),
    "eye_dark": hex_rgb("#182238"),
    "eye_hi": hex_rgb("#55c8ff"),
    "eye_lo": hex_rgb("#1e7ae6"),
    "mouth_smug": hex_rgb("#7c4452"),
    "mouth": hex_rgb("#e87a8c"),
    "mouth_deep": hex_rgb("#9c3b4f"),
    "bag": hex_rgb("#56171d"),
    "bag_hi": hex_rgb("#7d272f"),
    "bag_dark": hex_rgb("#350c10"),
}

NEON = {
    "accent": hex_rgb("#38f2ff"),
    "accent2": hex_rgb("#ff5cd6"),
    "outline": hex_rgb("#131029"),
    "hair_dark": hex_rgb("#221e4f"),
    "hair": hex_rgb("#3b367d"),
    "hair_hi": hex_rgb("#7872d4"),
    "cyan": hex_rgb("#32f0ff"),
    "cyan_hi": hex_rgb("#b6fdff"),
    "pink": hex_rgb("#ff5cd6"),
    "pink_hi": hex_rgb("#ffb8ee"),
    "skin": hex_rgb("#fff1eb"),
    "skin_sh": hex_rgb("#e8cdc6"),
    "blush": hex_rgb("#ffa3ca"),
    "white": hex_rgb("#ffffff"),
    "eye_hi": hex_rgb("#32e8ff"),
    "eye_lo": hex_rgb("#1e6ec4"),
    "eye_dark": hex_rgb("#141030"),
    "mouth": hex_rgb("#d66b96"),
    "mouth_deep": hex_rgb("#8a2b56"),
    "jacket": hex_rgb("#1b1a36"),
    "jacket_hi": hex_rgb("#32305c"),
    "skirt": hex_rgb("#16152c"),
}

CLAUDE = {
    "accent": hex_rgb("#e08a64"),
    "accent2": hex_rgb("#f3c9a8"),
    "core": hex_rgb("#ffe2d2"),
    "color": hex_rgb("#d97757"),
    "edge": hex_rgb("#a5503a"),
    "white": hex_rgb("#fff8f2"),
    "visor": hex_rgb("#261a18"),
    "stick": hex_rgb("#36241f"),
    "stick_hi": hex_rgb("#5e3d33"),
    "eye_dark": hex_rgb("#2b1510"),
    "wood": hex_rgb("#edd2a4"),
    "wood_tip": hex_rgb("#fff5df"),
    "sweat": hex_rgb("#7ce8ff"),
}


def _pal_tuples(d: dict[str, np.ndarray]) -> dict[str, tuple[float, float, float]]:
    return {k: (float(v[0]), float(v[1]), float(v[2])) for k, v in d.items()}


_GEMMA_T = _pal_tuples(GEMMA)
_NEON_T = _pal_tuples(NEON)
_CLAUDE_T = _pal_tuples(CLAUDE)
_ZERO_T = (0.0, 0.0, 0.0)


# -----------------------------------------------------------------------------
# Local 3D character frame helper (closed-form trig + zero-alloc transforms)
# -----------------------------------------------------------------------------
def _rot_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Build 3x3 orthonormal rotation matrix (columns: local +X viewer-right, +Y up, +Z face-fwd)."""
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


def _xform(pos: np.ndarray, R: np.ndarray, scale: float, lx: float, ly: float, lz: float) -> np.ndarray:
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    return np.array(
        (
            px + scale * (float(R[0, 0]) * lx + float(R[0, 1]) * ly + float(R[0, 2]) * lz),
            py + scale * (float(R[1, 0]) * lx + float(R[1, 1]) * ly + float(R[1, 2]) * lz),
            pz + scale * (float(R[2, 0]) * lx + float(R[2, 1]) * ly + float(R[2, 2]) * lz),
        ),
        F32,
    )


class _LocalFrame:
    """Fast scalar local-to-world transform helper (zero NumPy array allocations per point)."""

    __slots__ = ("px", "py", "pz", "s00", "s01", "s02", "s10", "s11", "s12", "s20", "s21", "s22", "R", "sc")

    def __init__(self, pos, R: np.ndarray, scale: float):
        self.px, self.py, self.pz = _xyz(pos)
        self.R = R
        self.sc = scale
        self.s00 = float(R[0, 0]) * scale
        self.s01 = float(R[0, 1]) * scale
        self.s02 = float(R[0, 2]) * scale
        self.s10 = float(R[1, 0]) * scale
        self.s11 = float(R[1, 1]) * scale
        self.s12 = float(R[1, 2]) * scale
        self.s20 = float(R[2, 0]) * scale
        self.s21 = float(R[2, 1]) * scale
        self.s22 = float(R[2, 2]) * scale

    def pt(self, lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (
            self.px + self.s00 * lx + self.s01 * ly + self.s02 * lz,
            self.py + self.s10 * lx + self.s11 * ly + self.s12 * lz,
            self.pz + self.s20 * lx + self.s21 * ly + self.s22 * lz,
        )

    def vec(self, lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (
            self.s00 * lx + self.s01 * ly + self.s02 * lz,
            self.s10 * lx + self.s11 * ly + self.s12 * lz,
            self.s20 * lx + self.s21 * ly + self.s22 * lz,
        )


def _add_cap(
    caps: list,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    c0: tuple[float, float, float],
    r1: float | None = None,
    c1: tuple[float, float, float] | None = None,
    mat_id: int = MAT_CHAR,
    spec: float = 0.14,
    spec_power: float = 22.0,
    emissive: float = 0.0,
) -> None:
    if c1 is None:
        c1 = c0
    caps.append((
        p0[0], p0[1], p0[2],
        p1[0], p1[1], p1[2],
        r0, r0 if r1 is None else r1,
        c0[0], c0[1], c0[2],
        c1[0], c1[1], c1[2],
        mat_id, spec, spec_power, emissive,
    ))


def _add_ell(
    ells: list,
    c: tuple[float, float, float],
    rad,
    col: tuple[float, float, float],
    rot=None,
    mat_id: int = MAT_CHAR,
    spec: float = 0.14,
    spec_power: float = 24.0,
    emissive: float = 0.0,
    rim_col: tuple[float, float, float] = _ZERO_T,
    rim_str: float = 0.0,
) -> None:
    if isinstance(rad, tuple):
        rx, ry, rz = rad
    else:
        rx = ry = rz = float(rad)
    ells.append((
        c[0], c[1], c[2],
        rx, ry, rz,
        rot,
        col[0], col[1], col[2],
        mat_id, spec, spec_power, emissive,
        rim_col[0], rim_col[1], rim_col[2], rim_str,
    ))


def _resolve_arm_pose_t(spec, side: int, outfit: str, t: float, sh_y: float = 1.15, sh_x: float = 0.19):
    """Zero-allocation arm pose resolver returning plain 3-tuples `(sh, elb, hnd, is_point)`."""
    sx0, sy0, sz0 = side * sh_x, sh_y, 0.0

    if spec is None:
        if outfit == "dj":
            if side < 0:
                spec = "decks"
            else:
                spec = "wave" if math.sin(t * 0.9) > 0.35 else "decks"
        elif outfit in ("snow", "winter"):
            spec = "balance"
        elif outfit in ("kart", "racer"):
            spec = "steer"
        elif outfit in ("campfire", "cozy"):
            spec = "warm"
        elif outfit in ("whiplash", "sailor"):
            spec = "point" if side > 0 else "fist"
        else:
            spec = "rest"

    sh = (sx0, sy0, sz0)
    if isinstance(spec, str):
        s = spec.lower()
        if s == "point":
            wag = 0.045 * math.sin(t * 7.5)
            ex, ey, ez = sx0 + side * 0.21, sy0 + 0.15 + wag * 0.4, 0.10
            return sh, (ex, ey, ez), (ex + side * 0.19, ey + 0.21 + wag, ez + 0.10), True
        if s == "fist":
            bob = 0.025 * math.sin(t * 5.0)
            ex, ey, ez = sx0 + side * 0.13, sy0 - 0.17, 0.06
            return sh, (ex, ey, ez), (ex - side * 0.02, ey + 0.16 + bob, ez + 0.13), False
        if s == "clap":
            gap = 0.02 + 0.10 * (0.5 + 0.5 * math.sin(t * 14.0))
            return sh, (sx0 + side * 0.09, sy0 - 0.14, 0.16), (side * gap, sh_y - 0.08, 0.30), False
        if s == "conduct":
            sw_x = 0.12 * math.sin(t * 8.0 + side * 0.6)
            sw_y = 0.14 * math.cos(t * 8.0)
            ex, ey, ez = sx0 + side * 0.14, sy0 + 0.02 + sw_y * 0.4, 0.16
            return sh, (ex, ey, ez), (ex + side * 0.08 + sw_x, ey + 0.16 + sw_y, ez + 0.16), True
        if s == "roast":
            sw = 0.025 * math.sin(t * 2.8)
            ex, ey, ez = sx0 + side * 0.04, sy0 - 0.15, 0.18
            return sh, (ex, ey, ez), (ex - side * 0.06, ey + 0.03 + sw, ez + 0.24), False
        if s == "guitar_l":
            fr = 0.04 * math.sin(t * 6.5)
            ex, ey, ez = sx0 + side * 0.14, sy0 - 0.16, 0.15
            return sh, (ex, ey, ez), (ex + side * (0.16 + fr), ey + 0.02 + 0.03 * math.cos(t * 6.5), ez + 0.16), False
        if s == "guitar_r":
            st = 0.065 * math.sin(t * 14.0)
            ex, ey, ez = sx0 + side * 0.10, sy0 - 0.16, 0.14
            return sh, (ex, ey, ez), (ex - side * 0.15, ey - 0.05 + st, ez + 0.16), False
        if s == "piano":
            tap = 0.035 * math.sin(t * 11.0 + side * 1.7)
            drift = 0.04 * math.sin(t * 3.2 + side)
            ex, ey, ez = sx0 + side * 0.08, sy0 - 0.17, 0.16
            return sh, (ex, ey, ez), (ex + drift, ey - 0.03 + tap, ez + 0.22), False
        if s == "violin_l":
            vib = 0.018 * math.sin(t * 16.0)
            ex, ey, ez = sx0 + side * 0.06, sy0 - 0.08, 0.22
            return sh, (ex, ey, ez), (ex - side * 0.02 + vib, ey + 0.16, ez + 0.18), False
        if s == "violin_r":
            bow = 0.15 * math.sin(t * 5.2)
            ex, ey, ez = sx0 + side * (0.16 + bow * 0.5), sy0 - 0.04, 0.16
            return sh, (ex, ey, ez), (ex - side * (0.10 - bow * 0.6), ey + 0.06 + 0.04 * math.cos(t * 5.2), ez + 0.16), False
        if s == "drum_up":
            ex, ey, ez = sx0 + side * 0.14, sy0 + 0.04, 0.16
            return sh, (ex, ey, ez), (ex - side * 0.02, ey + 0.22, ez + 0.15), False
        if s == "drum_hit":
            ex, ey, ez = sx0 + side * 0.12, sy0 - 0.11, 0.19
            return sh, (ex, ey, ez), (ex - side * 0.05, ey - 0.09, ez + 0.22), False
        if s == "tea":
            sip = 0.04 * math.sin(t * 2.2)
            ex, ey, ez = sx0 + side * 0.07, sy0 - 0.15, 0.15
            return sh, (ex, ey, ez), (ex - side * 0.11, ey + 0.12 + sip, ez + 0.14), False
        if s == "craft":
            wk = 0.04 * math.sin(t * 9.0 + side * 1.6)
            ex, ey, ez = sx0 + side * 0.06, sy0 - 0.16, 0.16
            return sh, (ex, ey, ez), (ex - side * 0.10 + wk * 0.5, ey - 0.03 + wk, ez + 0.20), False
        if s == "swim":
            ph = t * 5.0 + (0.0 if side < 0 else math.pi)
            sw_z = 0.20 + 0.14 * math.sin(ph)
            sw_y = -0.04 + 0.12 * math.cos(ph)
            ex, ey, ez = sx0 + side * 0.16, sy0 + sw_y * 0.5, sw_z * 0.55
            return sh, (ex, ey, ez), (ex + side * 0.10, ey + sw_y, ez + sw_z * 0.65), False
        if s == "dance":
            ph = t * 6.8 + (0.0 if side < 0 else math.pi * 0.85)
            ex, ey, ez = sx0 + side * (0.18 + 0.06 * math.sin(ph)), sy0 + 0.04 + 0.12 * math.cos(ph), 0.10
            return sh, (ex, ey, ez), (ex + side * (0.08 + 0.08 * math.cos(ph)), ey + 0.18 + 0.10 * math.sin(ph), ez + 0.12), False
        if s == "toast":
            bob = 0.045 * math.sin(t * 5.6 + side * 0.6)
            ex, ey, ez = sx0 + side * 0.10, sy0 - 0.05 + bob * 0.4, 0.18
            return sh, (ex, ey, ez), (ex - side * 0.06, ey + 0.17 + bob, ez + 0.16), False
        if s == "hold_gift":
            bob = 0.028 * math.sin(t * 6.2)
            return sh, (sx0 + side * 0.09, sy0 - 0.15 + bob * 0.5, 0.14), (side * 0.13, sh_y - 0.14 + bob, 0.30), False
        if s == "reach_up":
            sw = 0.035 * math.sin(t * 3.8 + side)
            ex, ey, ez = sx0 + side * 0.11, sy0 + 0.18, 0.13
            return sh, (ex, ey, ez), (ex - side * 0.02 + sw, ey + 0.23, ez + 0.14), False
        if s == "clasp":
            breathe = 0.014 * math.sin(t * 2.2)
            return sh, (sx0 + side * 0.08, sy0 - 0.16, 0.12), (side * 0.03, sh_y - 0.14 + breathe, 0.24), False
        if s == "bat_paw":
            ph = t * 7.8 + (0.0 if side < 0 else math.pi)
            sw_x = 0.11 * math.sin(ph)
            sw_y = -0.07 * abs(math.sin(ph))
            ex, ey, ez = sx0 + side * 0.13, sy0 - 0.04 + sw_y * 0.5, 0.17
            return sh, (ex, ey, ez), (ex + side * 0.04 + sw_x, ey + 0.08 + sw_y, ez + 0.18), False
        if s in ("up", "cheer", "hype"):
            bob = 0.07 * math.sin(t * 6.5 + side)
            ex, ey, ez = sx0 + side * 0.15, sy0 + 0.13 + bob * 0.5, 0.11
            return sh, (ex, ey, ez), (ex + side * 0.08, ey + 0.23 + bob, ez + 0.08), False
        if s == "wave":
            sw = 0.10 * math.sin(t * 7.5 + side)
            ex, ey, ez = sx0 + side * 0.17, sy0 + 0.10, 0.12
            return sh, (ex, ey, ez), (ex + side * (0.06 + sw), ey + 0.22, ez + 0.09), False
        if s == "decks":
            mv = 0.04 * math.sin(t * 8.0 + side * 1.4)
            ex, ey, ez = sx0 + side * 0.08, sy0 - 0.15, 0.17
            return sh, (ex, ey, ez), (ex - side * 0.04 + mv, ey - 0.05, ez + 0.21), False
        if s == "steer":
            ex, ey, ez = sx0 + side * 0.06, sy0 - 0.09, 0.19
            return sh, (ex, ey, ez), (ex - side * 0.05, ey + 0.02, ez + 0.21), False
        if s == "balance":
            sw = 0.06 * math.sin(t * 4.0 + side * 1.5)
            ex, ey, ez = sx0 + side * 0.24, sy0 - 0.04 + sw, 0.05
            return sh, (ex, ey, ez), (ex + side * 0.22, ey + 0.03 + sw, ez + 0.07), False
        if s == "warm":
            w = 0.02 * math.sin(t * 3.0 + side)
            ex, ey, ez = sx0 + side * 0.05, sy0 - 0.15, 0.17
            return sh, (ex, ey, ez), (ex - side * 0.08, ey + 0.02 + w, ez + 0.19), False
        if s == "hip":
            return sh, (sx0 + side * 0.18, sy0 - 0.14, 0.02), (side * 0.16, sh_y - 0.24, 0.08), False
        sw = 0.025 * math.sin(t * 2.4 + side)
        ex, ey, ez = sx0 + side * 0.07, sy0 - 0.20, 0.03 + sw
        return sh, (ex, ey, ez), (ex + side * 0.03, ey - 0.19, ez + 0.05 + sw), False

    pitch = float(spec[0]) if len(spec) >= 1 else 0.0
    spread = float(spec[1]) if len(spec) >= 2 else 0.25
    bend = float(spec[2]) if len(spec) >= 3 else 0.35
    cs, ss = math.cos(spread), math.sin(spread)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ex = sx0 + 0.22 * (side * ss)
    ey = sy0 + 0.22 * (-cp * cs)
    ez = sz0 + 0.22 * (sp * cs)
    p2 = pitch + bend
    s2 = max(0.0, spread - 0.14)
    cs2, ss2 = math.cos(s2), math.sin(s2)
    cp2, sp2 = math.cos(p2), math.sin(p2)
    hx = ex + 0.21 * (side * ss2)
    hy = ey + 0.21 * (-cp2 * cs2)
    hz = ez + 0.21 * (sp2 * cs2)
    return sh, (ex, ey, ez), (hx, hy, hz), False


def _resolve_arm_pose(spec, side: int, outfit: str, t: float, sh_y: float = 1.15, sh_x: float = 0.19):
    """Backwards-compatible wrapper returning float32 arrays `(shoulder, elbow, hand, is_point)`."""
    sh, elb, hnd, is_pt = _resolve_arm_pose_t(spec, side, outfit, t, sh_y=sh_y, sh_x=sh_x)
    return np.array(sh, F32), np.array(elb, F32), np.array(hnd, F32), is_pt


# -----------------------------------------------------------------------------
# 3D Anime Head & Outfit Surface Shaders (cached + masked for 2x-3x less work!)
# -----------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _make_gemma_head_shader(expr: str):
    """Official Gemma-chan face shader: wispy sky-cyan bangs, iconic half-lidded
    smug sky-blue eyes with dark lashes, soft blush, and smug grin / open laugh."""
    hair = GEMMA["hair"]
    hair_hi = GEMMA["hair_hi"]
    hair_sh = GEMMA["hair_sh"]
    skin = GEMMA["skin"]
    skin_sh = GEMMA["skin_sh"]
    blush = GEMMA["blush"]
    eye_dark = GEMMA["eye_dark"]
    eye_hi = GEMMA["eye_hi"]
    eye_lo = GEMMA["eye_lo"]
    white = GEMMA["white"]
    mouth_col = GEMMA["mouth"]
    mouth_deep = GEMMA["mouth_deep"]
    mouth_smug = GEMMA["mouth_smug"]

    ex_key = (expr or "smug").strip().lower()
    blush_str = F32(0.75) if ex_key in ("happy", "hype", "wink", "tease") else F32(0.58)
    is_smug_lids = ex_key in ("idle", "smug", "tease", "focused", "determined")
    inv_bh_x = F32(1.0 / 0.17)
    inv_bh_y = F32(1.0 / 0.10)
    inv_ew = F32(1.0 / 0.185)
    eh_val = 0.135 if is_smug_lids else 0.165
    inv_eh = F32(1.0 / eh_val)
    inv_ir_x = F32(1.0 / 0.115)
    inv_ir_y = F32(1.0 / 0.125)
    inv_pu_x = F32(1.0 / 0.055)
    inv_pu_y = F32(1.0 / 0.060)
    spark_r2 = F32(0.042 * 0.042)
    spark2_r2 = F32(0.030 * 0.030)
    eye_em = eye_hi * F32(0.22)
    spark_em = white * F32(0.45 if ex_key == "awe" else 0.35)

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)

        chin = ((-ly - F32(0.38)) * F32(1.5)).clip(F32(0.0), F32(0.45))[:, None]
        out[:] = skin + (skin_sh - skin) * chin

        lx7 = lx * F32(7.0)
        bangs_y = (
            F32(0.14)
            + F32(0.055) * np.exp(-(lx7 * lx7))
            + F32(0.045) * np.cos(lx * F32(10.5))
            - F32(0.05) * (lx * lx)
        )
        side_lock_x = F32(0.66) - F32(0.10) * np.maximum(-ly, F32(0.0))
        is_hair = (
            (lz < F32(0.24))
            | (ly > bangs_y)
            | ((np.abs(lx) > side_lock_x) & (lz < F32(0.75)) & (ly > F32(-0.72)))
        )

        # Crisp subtle cyan bang cast-shadow on forehead
        bang_sh = (~is_hair) & (lz > F32(0.24)) & (ly > bangs_y - F32(0.085))
        if bang_sh.any():
            out[bang_sh] = out[bang_sh] * F32(0.84) + hair_sh * F32(0.12)

        # Compute hair strands/ring ONLY on hair pixels!
        if is_hair.any():
            hi = is_hair.nonzero()[0]
            hlx, hly, hlz = lx[hi], ly[hi], lz[hi]
            strands = F32(0.5) + F32(0.5) * np.sin(np.arctan2(hlx, hlz) * F32(18.0))
            ry_h = (hly - F32(0.40)) * F32(4.6)
            ring = np.exp(-(ry_h * ry_h)) * (F32(0.65) + F32(0.35) * strands) * F32(0.65)
            low_sh = ((-hly - F32(0.04)) * F32(1.4)).clip(F32(0.0), F32(0.65))
            tip_tint = ((F32(0.24) - hly) * F32(2.6)).clip(F32(0.0), F32(0.48)) * (hlz > F32(0.25))
            mix_sh = np.maximum(low_sh, tip_tint)[:, None]
            hc = hair + (hair_sh - hair) * mix_sh
            hc = hc + (hair_hi - hc) * ring[:, None]
            out[hi] = hc

        face = (~is_hair) & (lz > F32(0.28))
        if not face.any():
            return out, em

        # Compute blush, eyes, and mouth ONLY on face pixels!
        fi = face.nonzero()[0]
        flx, fly = lx[fi], ly[fi]
        fout = out[fi]
        fem = em[fi]

        by_b = (fly + F32(0.23)) * inv_bh_y
        by_b2 = by_b * by_b
        bxl = (flx + F32(0.42)) * inv_bh_x
        bxr = (flx - F32(0.42)) * inv_bh_x
        b_d2 = np.minimum(bxl * bxl, bxr * bxr) + by_b2
        bw = (np.exp(-b_d2 * F32(1.45)) * blush_str)[:, None]
        fout = fout + (blush - fout) * bw

        ey = fly + F32(0.06)
        for side_x in (-0.31, 0.31):
            ex = flx - F32(side_x)
            if ex_key == "blink":
                arc = (np.abs(ex) < F32(0.17)) & (np.abs(ey - (F32(-0.04) + F32(1.7) * ex * ex)) < F32(0.036))
                if arc.any():
                    fout[arc] = eye_dark
                continue
            if ex_key in ("happy", "hype") or (ex_key == "wink" and side_x > 0.0):
                arc = (np.abs(ex) < F32(0.17)) & (np.abs(ey - (F32(0.05) - F32(2.2) * ex * ex)) < F32(0.040))
                if arc.any():
                    fout[arc] = eye_dark
                continue

            if ex_key in ("focused", "determined"):
                lid_y = F32(0.055) + F32(-side_x * (0.14 / 0.31)) * ex
            else:
                lid_y = F32(0.055) if is_smug_lids else F32(0.105)

            exw = ex * inv_ew
            eyh = ey * inv_eh
            in_eye = ((exw * exw + eyh * eyh) < F32(1.08)) & (ey < lid_y)
            if in_eye.any():
                ei_loc = in_eye.nonzero()[0]
                fout[ei_loc] = white
                e_ex, e_ey = ex[ei_loc], ey[ei_loc]
                irx = e_ex * inv_ir_x
                iry = (e_ey + F32(0.01)) * inv_ir_y
                iris_m = (irx * irx + iry * iry) < F32(1.0)
                if iris_m.any():
                    ii = ei_loc[iris_m]
                    i_ex, i_ey = e_ex[iris_m], e_ey[iris_m]
                    gt = (((i_ey + F32(0.12)) * F32(1.0 / 0.22)).clip(F32(0.0), F32(1.0)) * F32(0.75))[:, None]
                    fout[ii] = eye_hi + (eye_lo - eye_hi) * gt
                    fem[ii] = eye_em
                    px_e = i_ex * inv_pu_x
                    py_e = (i_ey + F32(0.005)) * inv_pu_y
                    pup = (px_e * px_e + py_e * py_e) < F32(1.0)
                    if pup.any():
                        fout[ii[pup]] = eye_dark

                dx_s = e_ex + F32(0.045)
                dy_s = e_ey - F32(0.022)
                spark = (dx_s * dx_s + dy_s * dy_s) < spark_r2
                if ex_key == "awe":
                    dx_s2 = e_ex - F32(0.045)
                    dy_s2 = e_ey + F32(0.035)
                    spark = spark | ((dx_s2 * dx_s2 + dy_s2 * dy_s2) < spark2_r2)
                if spark.any():
                    si = ei_loc[spark]
                    fout[si] = white
                    fem[si] = spark_em

            lash = (np.abs(ex) < F32(0.205)) & (ey >= lid_y - F32(0.025)) & (ey <= lid_y + F32(0.048))
            if lash.any():
                fout[lash] = eye_dark

        mx = flx
        my = fly + F32(0.35)
        if ex_key in ("talk", "happy", "hype", "sing", "tease"):
            mxn = mx * F32(1.0 / 0.125)
            myn = my * F32(1.0 / 0.088)
            in_m = (mxn * mxn + myn * myn) < F32(1.0)
            if in_m.any():
                fout[in_m] = mouth_col
                deep = in_m & (my > F32(0.01))
                if deep.any():
                    fout[deep] = mouth_deep
        elif ex_key == "awe":
            mxn = mx * F32(1.0 / 0.068)
            myn = my * F32(1.0 / 0.058)
            in_a = (mxn * mxn + myn * myn) < F32(1.0)
            if in_a.any():
                fout[in_a] = mouth_col
        elif ex_key in ("smug", "idle", "wink", "blink"):
            mxn = mx * F32(1.0 / 0.145)
            s_curve = F32(0.042) * (mxn * mxn) - F32(0.018)
            m_line = (np.abs(mx) < F32(0.155)) & (np.abs(my - s_curve) < F32(0.028))
            if m_line.any():
                fout[m_line] = mouth_smug
            lip = (np.abs(mx) < F32(0.10)) & (my < s_curve - F32(0.015)) & (my > s_curve - F32(0.055))
            if lip.any():
                fout[lip] = fout[lip] * F32(0.55) + mouth_col * F32(0.45)
        else:
            mxn = mx * F32(1.0 / 0.11)
            s_curve = F32(0.025) * (mxn * mxn)
            m_line = (np.abs(mx) < F32(0.115)) & (np.abs(my - s_curve) < F32(0.024))
            if m_line.any():
                fout[m_line] = mouth_smug

        out[fi] = fout
        em[fi] = fem
        return out, em

    return surface_fn


def _make_g_badge_shader():
    """Paint the crisp white-rimmed circular 4-color Google `G` badge on Gemma's beret!"""
    w = GEMMA["white"]
    r_c = GEMMA["pin_r"]
    y_c = GEMMA["pin_y"]
    g_c = GEMMA["pin_g"]
    b_c = GEMMA["pin_b"]
    rim_sh = GEMMA["collar_sh"]
    w_em = w * F32(0.18)
    r_em = r_c * F32(0.32)
    y_em = y_c * F32(0.32)
    g_em = g_c * F32(0.32)
    b_em = b_c * F32(0.32)

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        out[:] = w
        em = np.empty((n, 3), F32)
        em[:] = w_em

        rr2 = lx * lx + ly * ly
        bevel = (rr2 > F32(0.84 * 0.84)) | (lz < F32(0.15))
        if bevel.any():
            out[bevel] = rim_sh

        front = lz > F32(0.18)
        ring = front & (rr2 >= F32(0.36 * 0.36)) & (rr2 <= F32(0.76 * 0.76))
        if ring.any():
            ri = ring.nonzero()[0]
            ang = np.arctan2(ly[ri], lx[ri])
            not_gap = ~((ang > F32(0.10)) & (ang < F32(0.72)))
            if not_gap.any():
                ri = ri[not_gap]
                ang = ang[not_gap]
                is_r = (ang >= F32(0.72)) & (ang < F32(2.35))
                is_y = (ang >= F32(2.35)) | (ang < F32(-2.35))
                is_g = (ang >= F32(-2.35)) & (ang < F32(-0.78))
                is_b = (ang >= F32(-0.78)) & (ang <= F32(0.10))
                if is_r.any():
                    out[ri[is_r]] = r_c; em[ri[is_r]] = r_em
                if is_y.any():
                    out[ri[is_y]] = y_c; em[ri[is_y]] = y_em
                if is_g.any():
                    out[ri[is_g]] = g_c; em[ri[is_g]] = g_em
                if is_b.any():
                    out[ri[is_b]] = b_c; em[ri[is_b]] = b_em

        bar = front & (lx >= F32(0.02)) & (lx <= F32(0.76)) & (np.abs(ly + F32(0.02)) < F32(0.16))
        if bar.any():
            out[bar] = b_c
            em[bar] = b_em

        return out, em

    return surface_fn


_G_BADGE_SHADER = _make_g_badge_shader()


# Precomputed 14-pleat A-line skirt mesh template (4 rings: waist -> stripe -> hem)
def _build_skirt_template(n_seg: int = 14):
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=F32)
    pleat_r = (1.0 + 0.055 * ((np.arange(n_seg) % 2) * 2.0 - 1.0)).astype(F32)
    ca = np.cos(ang) * pleat_r
    sa = np.sin(ang) * pleat_r
    rings = ((1.0, 0.0), (0.20, 0.80), (0.09, 0.91), (0.0, 1.0))
    tris = []
    band_id = []
    pleat_parity = []
    for r in range(3):
        b0 = r * n_seg
        b1 = (r + 1) * n_seg
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append((b0 + i, b1 + i, b1 + j))
            tris.append((b0 + i, b1 + j, b0 + j))
            band_id.extend((r, r))
            pleat_parity.extend((i % 2, i % 2))
    # Precompute vectorized ring-tiled arrays for zero-loop skirt vertex generation
    yf_arr = np.repeat(np.array([r[0] for r in rings], F32), n_seg)
    rf_arr = np.repeat(np.array([r[1] for r in rings], F32), n_seg)
    ca_rep = np.tile(ca, 4)
    sa_rep = np.tile(sa * F32(0.92), 4)
    return (
        ca,
        sa,
        rings,
        np.array(tris, I32),
        np.array(band_id, I32),
        np.array(pleat_parity, I32),
        yf_arr,
        rf_arr,
        ca_rep,
        sa_rep,
    )


(
    _SKIRT_CA,
    _SKIRT_SA,
    _SKIRT_RINGS,
    _SKIRT_TRIS,
    _SKIRT_BAND,
    _SKIRT_PARITY,
    _SKIRT_YF,
    _SKIRT_RF,
    _SKIRT_CA_REP,
    _SKIRT_SA_REP,
) = _build_skirt_template(14)

_SKIRT_COL_CACHE: dict[tuple, np.ndarray] = {}


def _skirt_colors(base_col: np.ndarray, dark_col: np.ndarray, stripe_col: np.ndarray) -> np.ndarray:
    key = (id(base_col), id(dark_col), id(stripe_col))
    cols = _SKIRT_COL_CACHE.get(key)
    if cols is None:
        if len(_SKIRT_COL_CACHE) > 32:
            _SKIRT_COL_CACHE.clear()
        cols = np.where(
            (_SKIRT_BAND == 1)[:, None],
            stripe_col[None, :],
            np.where((_SKIRT_PARITY == 0)[:, None], base_col[None, :], dark_col[None, :]),
        ).astype(F32)
        _SKIRT_COL_CACHE[key] = cols
    return cols


def _draw_pleated_skirt_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos: np.ndarray,
    R: np.ndarray,
    sc: float,
    y_bot: float,
    y_top: float,
    r_bot: float,
    r_top: float,
    base_col: np.ndarray,
    dark_col: np.ndarray,
    stripe_col: np.ndarray,
    ldir: np.ndarray,
    point_lights,
) -> None:
    """Crisp flat-hemmed 3D pleated A-line skirt with white/accent bottom hem stripe!"""
    rr = F32(r_top) + F32(r_bot - r_top) * _SKIRT_RF
    verts_l = np.empty((len(_SKIRT_YF), 3), F32)
    verts_l[:, 0] = _SKIRT_CA_REP * rr
    verts_l[:, 1] = F32(y_bot) + F32(y_top - y_bot) * _SKIRT_YF
    verts_l[:, 2] = _SKIRT_SA_REP * rr
    verts_w = pos[None, :] + (verts_l * F32(sc)) @ R.T
    cols = _skirt_colors(base_col, dark_col, stripe_col)
    rasterize_triangles(
        fb, cam, verts_w, _SKIRT_TRIS, cols, mat_ids=MAT_CHAR,
        light_dir=ldir, amb_sky=(0.30, 0.34, 0.44), amb_gnd=(0.14, 0.12, 0.18),
        point_lights=point_lights, cull_back=False, spec_strength=0.10,
    )


@functools.lru_cache(maxsize=32)
def _make_neon_head_shader(expr: str):
    """Refined Neon-chan anime face shader: sleek indigo bangs, electric cyan/pink
    side locks, half-lidded luminous cyan-blue eyes with dark lashes."""
    hair = NEON["hair"]
    hair_hi = NEON["hair_hi"]
    hair_sh = NEON["hair_dark"]
    skin = NEON["skin"]
    skin_sh = NEON["skin_sh"]
    blush = NEON["blush"]
    eye_dark = NEON["eye_dark"]
    eye_hi = NEON["eye_hi"]
    eye_lo = NEON["eye_lo"]
    white = NEON["white"]
    mouth_col = NEON["mouth"]
    mouth_deep = NEON["mouth_deep"]
    cyan = NEON["cyan"]
    pink = NEON["pink"]
    cyan_em = cyan * F32(0.38)
    pink_em = pink * F32(0.38)
    eye_em = eye_hi * F32(0.32)

    ex_key = (expr or "idle").strip().lower()
    is_cool_lids = ex_key in ("idle", "smug", "tease", "focused", "determined")
    inv_ew = F32(1.0 / 0.175)
    inv_eh = F32(1.0 / (0.135 if is_cool_lids else 0.16))
    lid_y = F32(0.055) if is_cool_lids else F32(0.10)
    spark_em = white * F32(0.45 if ex_key == "awe" else 0.36)
    spark_r2 = F32(0.042 * 0.042)
    spark2_r2 = F32(0.030 * 0.030)

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)

        chin = ((-ly - F32(0.38)) * F32(1.5)).clip(F32(0.0), F32(0.45))[:, None]
        out[:] = skin + (skin_sh - skin) * chin

        bangs_y = F32(0.16) + F32(0.095) * np.cos((np.abs(lx) - F32(0.30)) * F32(5.6))
        side_lock_x = F32(0.65) - F32(0.10) * np.maximum(-ly, F32(0.0))
        is_hair = (
            (lz < F32(0.24))
            | (ly > bangs_y)
            | ((np.abs(lx) > side_lock_x) & (lz < F32(0.75)) & (ly > F32(-0.72)))
        )

        bang_sh = (~is_hair) & (lz > F32(0.24)) & (ly > bangs_y - F32(0.08))
        if bang_sh.any():
            out[bang_sh] = out[bang_sh] * F32(0.84) + hair_sh * F32(0.12)

        if is_hair.any():
            hi = is_hair.nonzero()[0]
            hlx, hly, hlz = lx[hi], ly[hi], lz[hi]
            strands = F32(0.5) + F32(0.5) * np.sin(np.arctan2(hlx, hlz) * F32(18.0))
            ry_h = (hly - F32(0.40)) * F32(4.6)
            ring = np.exp(-(ry_h * ry_h)) * (F32(0.65) + F32(0.35) * strands) * F32(0.62)
            low_sh = ((-hly - F32(0.04)) * F32(1.4)).clip(F32(0.0), F32(0.72))[:, None]
            hc = hair + (hair_sh - hair) * low_sh
            hc = hc + (hair_hi - hc) * ring[:, None]

            front_h = (hly < F32(0.22)) & (hlz > F32(-0.25))
            c_str = front_h & (hlx < F32(-0.55))
            p_str = front_h & (hlx > F32(0.55))
            if c_str.any():
                hc[c_str] = cyan
                em[hi[c_str]] = cyan_em
            if p_str.any():
                hc[p_str] = pink
                em[hi[p_str]] = pink_em
            out[hi] = hc

        face = (~is_hair) & (lz > F32(0.28))
        if not face.any():
            return out, em

        fi = face.nonzero()[0]
        flx, fly = lx[fi], ly[fi]
        fout = out[fi]
        fem = em[fi]

        by_b = (fly + F32(0.23)) * F32(10.0)
        bxl = (flx + F32(0.42)) * F32(1.0 / 0.16)
        bxr = (flx - F32(0.42)) * F32(1.0 / 0.16)
        bw = (np.exp(-(np.minimum(bxl * bxl, bxr * bxr) + by_b * by_b) * F32(1.45)) * F32(0.52))[:, None]
        fout = fout + (blush - fout) * bw

        ey = fly + F32(0.05)
        for side_x in (-0.30, 0.30):
            ex = flx - F32(side_x)
            if ex_key == "blink":
                arc = (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(-0.04) + F32(1.7) * ex * ex)) < F32(0.036))
                if arc.any():
                    fout[arc] = eye_dark
                continue
            if ex_key in ("happy", "hype") or (ex_key == "wink" and side_x > 0.0):
                arc = (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(0.05) - F32(2.2) * ex * ex)) < F32(0.040))
                if arc.any():
                    fout[arc] = eye_dark
                continue

            exw = ex * inv_ew
            eyh = ey * inv_eh
            in_eye = ((exw * exw + eyh * eyh) < F32(1.08)) & (ey < lid_y)
            if in_eye.any():
                ei_loc = in_eye.nonzero()[0]
                fout[ei_loc] = white
                e_ex, e_ey = ex[ei_loc], ey[ei_loc]
                irx = e_ex * F32(1.0 / 0.115)
                iry = (e_ey + F32(0.01)) * F32(1.0 / 0.125)
                iris_m = (irx * irx + iry * iry) < F32(1.0)
                if iris_m.any():
                    ii = ei_loc[iris_m]
                    i_ex, i_ey = e_ex[iris_m], e_ey[iris_m]
                    gt = (((i_ey + F32(0.12)) * F32(1.0 / 0.22)).clip(F32(0.0), F32(1.0)) * F32(0.70))[:, None]
                    fout[ii] = eye_hi + (eye_lo - eye_hi) * gt
                    fem[ii] = eye_em
                    px_e = i_ex * F32(20.0)
                    py_e = (i_ey + F32(0.005)) * F32(1.0 / 0.055)
                    pup = (px_e * px_e + py_e * py_e) < F32(1.0)
                    if pup.any():
                        fout[ii[pup]] = eye_dark

                dx_s = e_ex + F32(0.045)
                dy_s = e_ey - F32(0.02)
                spark = (dx_s * dx_s + dy_s * dy_s) < spark_r2
                if ex_key == "awe":
                    dx_s2 = e_ex - F32(0.045)
                    dy_s2 = e_ey + F32(0.035)
                    spark = spark | ((dx_s2 * dx_s2 + dy_s2 * dy_s2) < spark2_r2)
                if spark.any():
                    si = ei_loc[spark]
                    fout[si] = white
                    fem[si] = spark_em

            lash = (np.abs(ex) < F32(0.195)) & (ey >= lid_y - F32(0.025)) & (ey <= lid_y + F32(0.046))
            if lash.any():
                fout[lash] = eye_dark

        mx = flx
        my = fly + F32(0.35)
        if ex_key in ("talk", "happy", "hype", "sing"):
            mxn = mx * F32(1.0 / 0.115)
            myn = my * F32(1.0 / 0.082)
            in_m = (mxn * mxn + myn * myn) < F32(1.0)
            if in_m.any():
                fout[in_m] = mouth_col
                deep = in_m & (my > F32(0.005))
                if deep.any():
                    fout[deep] = mouth_deep
        elif ex_key == "awe":
            mxn = mx * F32(1.0 / 0.068)
            myn = my * F32(1.0 / 0.058)
            in_a = (mxn * mxn + myn * myn) < F32(1.0)
            if in_a.any():
                fout[in_a] = mouth_col
        else:
            mxn = mx * F32(1.0 / 0.11)
            s_curve = F32(0.026) * (mxn * mxn) - F32(0.01)
            m_line = (np.abs(mx) < F32(0.115)) & (np.abs(my - s_curve) < F32(0.024))
            if m_line.any():
                fout[m_line] = mouth_col

        out[fi] = fout
        em[fi] = fem
        return out, em

    return surface_fn


# -----------------------------------------------------------------------------
# Shared humanoid accessories (append directly to character caps/ells batches!)
# -----------------------------------------------------------------------------
def _append_headphones(caps, ells, fr: _LocalFrame, head_y: float, body_col, led_col):
    sc = fr.sc
    R = fr.R
    pts = (
        fr.pt(-0.27, head_y + 0.02, 0.01),
        fr.pt(-0.23, head_y + 0.22, 0.01),
        fr.pt(0.00, head_y + 0.30, 0.01),
        fr.pt(0.23, head_y + 0.22, 0.01),
        fr.pt(0.27, head_y + 0.02, 0.01),
    )
    for i in range(4):
        _add_cap(caps, pts[i], pts[i + 1], 0.026 * sc, body_col, spec=0.35)
    for sx in (-0.27, 0.27):
        _add_ell(ells, fr.pt(sx, head_y - 0.02, 0.01), (0.062 * sc, 0.095 * sc, 0.090 * sc), body_col, rot=R, spec=0.4)
        _add_ell(
            ells,
            fr.pt(sx + (0.044 if sx > 0 else -0.044), head_y - 0.02, 0.01),
            (0.024 * sc, 0.060 * sc, 0.060 * sc),
            led_col, rot=R, mat_id=MAT_GLOW, emissive=0.75,
        )


def _append_goggles(caps, ells, fr: _LocalFrame, head_y: float, frame_col, lens_col, on_forehead=True):
    sc = fr.sc
    R = fr.R
    gy = head_y + (0.14 if on_forehead else -0.01)
    gz = 0.21 if on_forehead else 0.24
    for sx in (-1.0, 1.0):
        _add_cap(caps, fr.pt(sx * 0.25, gy, 0.02), fr.pt(sx * 0.17, gy, gz), 0.022 * sc, frame_col)
        _add_ell(ells, fr.pt(sx * 0.098, gy, gz + 0.015), (0.092 * sc, 0.062 * sc, 0.045 * sc), frame_col, rot=R, spec=0.45)
        _add_ell(
            ells, fr.pt(sx * 0.098, gy, gz + 0.036), (0.075 * sc, 0.048 * sc, 0.032 * sc),
            lens_col, rot=R, mat_id=MAT_GLOW, spec=0.85, emissive=0.45,
        )


def _append_scarf(caps, ells, fr: _LocalFrame, neck_y: float, col, col2, sway: float, t: float):
    sc = fr.sc
    _add_ell(ells, fr.pt(0.0, neck_y, 0.01), (0.165 * sc, 0.060 * sc, 0.155 * sc), col, rot=fr.R, spec=0.06)
    s1 = fr.pt(0.12, neck_y - 0.02, -0.12)
    s2 = fr.pt(0.20 + sway * 0.20, neck_y - 0.10 + 0.03 * math.sin(t * 7.0), -0.32)
    s3 = fr.pt(0.25 + sway * 0.38, neck_y - 0.16 + 0.05 * math.sin(t * 7.0 - 1.0), -0.50)
    _add_cap(caps, s1, s2, 0.048 * sc, col, r1=0.042 * sc, c1=col2, spec=0.06)
    _add_cap(caps, s2, s3, 0.042 * sc, col2, r1=0.030 * sc, c1=col, spec=0.06)


def _append_randoseru(caps, ells, fr: _LocalFrame, y_off: float):
    """Glossy maroon Japanese randoseru school backpack (official turnaround ref #1)."""
    sc = fr.sc
    R = fr.R
    gt = _GEMMA_T
    _add_ell(
        ells, fr.pt(0.0, 1.01 + y_off, -0.22), (0.195 * sc, 0.195 * sc, 0.115 * sc),
        gt["bag"], rot=R, spec=0.55, spec_power=36.0, rim_col=gt["bag_hi"], rim_str=0.22,
    )
    for sx in (-0.15, 0.15):
        p_back = fr.pt(sx, 1.15 + y_off, -0.16)
        p_sh = fr.pt(sx, 1.20 + y_off, 0.03)
        p_front = fr.pt(sx * 1.05, 0.94 + y_off, 0.11)
        _add_cap(caps, p_back, p_sh, 0.028 * sc, gt["bag_dark"], c1=gt["bag"], spec=0.35)
        _add_cap(caps, p_sh, p_front, 0.026 * sc, gt["bag"], c1=gt["bag_dark"], spec=0.35)
    for sx in (-0.09, 0.09):
        _add_ell(ells, fr.pt(sx, 0.87 + y_off, -0.32), 0.020 * sc, gt["collar_sh"], spec=0.85)


def _draw_glowstick(fb, cam, hand_w, R, scale, glowstick):
    col = GEMMA["accent"] if glowstick is True else v3(glowstick)
    hw = np.asarray(hand_w, F32)
    tip = hw + F32(scale) * (R @ np.array((0.07, 0.32, 0.11), F32))
    draw_line_3d(fb, cam, hw, tip, col, width_px=max(1.5, 2.2 * scale), mat_id=MAT_GLOW, additive=True, glow=0.8)
    draw_line_3d(fb, cam, hw, tip, np.array((1.0, 1.0, 1.0), F32), width_px=max(0.9, 1.1 * scale), mat_id=MAT_GLOW, additive=True)
    sx, sy, dz, ok = cam.project(tip)
    if bool(ok):
        fb.get_stamper().soft_splat(fb, sx, sy, dz, cam.pixel_radius(0.15 * scale, dz), col * F32(0.85), additive=True)


_R_BERET_LOCAL = _rot_matrix(0.0, -0.24, 0.14)
_R_BADGE_LOCAL = _rot_matrix(-0.28, -0.08, 0.10)


# -----------------------------------------------------------------------------
# Gemma-chan 3D (Reference-Accurate Turnaround + Smug Pointing Pose!)
# -----------------------------------------------------------------------------
def draw_gemma_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    scale: float = 1.0,
    outfit: str = "sailor",
    expr: str = "idle",
    arm_l=None,
    arm_r=None,
    head_bob: float = 0.0,
    hair_sway: float = 0.0,
    light_dir=(0.45, 0.78, 0.43),
    point_lights=(),
    headphones: bool = False,
    goggles: bool = False,
    glowstick=None,
    t: float = 0.0,
    seated: bool = False,
    backpack: bool = False,
    lod: int = 1,
) -> None:
    """Draw official reference-accurate Gemma-chan in 3D:
    flowing wavy sky-cyan hair (NO twin-tails!), deep navy beret + white-rimmed
    4-color Google `G` badge, half-lidded smug sky-blue eyes, white long-sleeve
    sailor blouse + big navy bow, navy pleated suspender skirt with gold diamond
    buttons & white bottom hem stripe, white tights, black Mary Janes, optional
    maroon randoseru backpack (`backpack=True`).
    """
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    out_k = (outfit or "sailor").strip().lower()
    is_seated = bool(seated) or out_k in ("kart", "racer")
    y_off = -0.34 if is_seated else 0.0
    fr = _LocalFrame(p, R, sc)

    mid_pt = fr.pt(0.0, 1.05 + y_off, 0.0)
    _, _, z_mid = cam._pt_to_cam(mid_pt[0], mid_pt[1], mid_pt[2])
    if z_mid <= cam._fnear or z_mid > 125.0:
        return

    ldir = normalize3(light_dir)
    clights = _compile_point_lights(point_lights)
    head_y = 1.43 + y_off + float(head_bob)
    neck_y = 1.22 + y_off + float(head_bob) * 0.4
    fast = int(lod) <= 0
    gt = _GEMMA_T

    blouse_col = gt["tights"] if out_k in ("snow", "winter") else gt["white"]
    blouse_sh = gt["collar_sh"]
    skirt_col_a = GEMMA["beret"]
    skirt_dark_a = GEMMA["navy_dark"]
    stripe_col_a = GEMMA["accent"] if out_k in ("snow", "winter") else GEMMA["white"]
    skirt_col = gt["beret"]
    skirt_dark = gt["navy_dark"]

    caps = []
    ells = []

    # --- 1. Slender White-Tights Legs & Black Mary Jane Shoes ---
    if not is_seated:
        stance_w = 0.135 if out_k in ("snow", "winter") else 0.095
        knee_z = 0.07 if out_k in ("snow", "winter") else 0.015
        for sx in (-1.0, 1.0):
            hip = fr.pt(sx * stance_w, 0.68 + y_off, 0.0)
            ankle = fr.pt(sx * (stance_w + 0.01), 0.08 + y_off, 0.01)
            if fast:
                _add_cap(caps, hip, ankle, 0.058 * sc, gt["tights"], r1=0.044 * sc, c1=gt["shoe"], spec=0.08)
            else:
                knee = fr.pt(sx * (stance_w + 0.01), 0.36 + y_off, knee_z)
                _add_cap(caps, hip, knee, 0.062 * sc, gt["tights"], r1=0.052 * sc, c1=gt["tights_sh"], spec=0.08)
                _add_cap(caps, knee, ankle, 0.050 * sc, gt["tights"], r1=0.042 * sc, c1=gt["tights_sh"], spec=0.08)
                _add_ell(
                    ells, fr.pt(sx * (stance_w + 0.01), 0.048 + y_off, 0.065),
                    (0.056 * sc, 0.045 * sc, 0.095 * sc), gt["shoe"], rot=R, spec=0.45, spec_power=32.0,
                )
                if out_k in ("snow", "winter"):
                    _add_cap(caps, fr.pt(sx * (stance_w + 0.01), 0.20 + y_off, 0.01), ankle, 0.056 * sc, gt["beret"], r1=0.060 * sc, spec=0.20)
    else:
        for sx in (-1.0, 1.0):
            _add_cap(
                caps, fr.pt(sx * 0.10, 0.68 + y_off, 0.02), fr.pt(sx * 0.11, 0.64 + y_off, 0.28),
                0.058 * sc, gt["tights"], r1=0.052 * sc, spec=0.10,
            )

    # --- 2. Navy Pleated A-Line Suspender Skirt + Crisp White Hem Stripe ---
    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc,
        y_bot=0.56 + y_off, y_top=0.96 + y_off, r_bot=0.295, r_top=0.140,
        base_col=skirt_col_a, dark_col=skirt_dark_a, stripe_col=stripe_col_a,
        ldir=ldir, point_lights=clights,
    )

    # --- 3. Crisp White Sailor Blouse + Navy Suspender Straps + Gold Diamond Buttons + Big Navy Bow ---
    _add_cap(
        caps, fr.pt(0.0, 0.96 + y_off, 0.0), fr.pt(0.0, 1.19 + y_off, 0.0),
        0.132 * sc, blouse_col, r1=0.148 * sc, c1=blouse_sh, spec=0.10,
    )
    if not fast:
        _add_ell(ells, fr.pt(0.0, 1.19 + y_off, -0.02), (0.185 * sc, 0.058 * sc, 0.155 * sc), gt["beret"], rot=R, spec=0.12)
        _add_ell(ells, fr.pt(0.0, 1.20 + y_off, 0.00), (0.168 * sc, 0.052 * sc, 0.138 * sc), blouse_col, rot=R, spec=0.10)
        for sx in (-0.078, 0.078):
            _add_cap(caps, fr.pt(sx, 0.95 + y_off, 0.118), fr.pt(sx * 1.15, 1.19 + y_off, 0.105), 0.019 * sc, skirt_dark, spec=0.14)
            _add_ell(
                ells, fr.pt(sx, 0.94 + y_off, 0.142), (0.022 * sc, 0.024 * sc, 0.016 * sc),
                gt["gold"], rot=R, mat_id=MAT_GLOW, emissive=0.30, spec=0.65,
            )

    bow_c = fr.pt(0.0, 1.115 + y_off, 0.152)
    if fast:
        _add_ell(ells, bow_c, (0.115 * sc, 0.048 * sc, 0.036 * sc), skirt_col, rot=R, spec=0.18)
    else:
        _add_ell(ells, bow_c, (0.036 * sc, 0.034 * sc, 0.032 * sc), skirt_dark, rot=R, spec=0.18)
        for sx in (-1.0, 1.0):
            _add_ell(ells, fr.pt(sx * 0.068, 1.125 + y_off, 0.155), (0.064 * sc, 0.044 * sc, 0.028 * sc), skirt_col, rot=R, spec=0.18)
            _add_cap(caps, fr.pt(sx * 0.018, 1.10 + y_off, 0.154), fr.pt(sx * 0.042, 1.02 + y_off, 0.155), 0.022 * sc, skirt_dark, r1=0.018 * sc, spec=0.16)

    # Slender neck
    _add_cap(caps, fr.pt(0.0, 1.20 + y_off, 0.0), fr.pt(0.0, head_y - 0.14, 0.0), 0.052 * sc, gt["skin_sh"], spec=0.06)

    if out_k in ("snow", "winter", "campfire", "cozy", "kart", "racer"):
        _append_scarf(caps, ells, fr, neck_y, gt["accent2"], gt["white"], hair_sway, t)

    if backpack:
        _append_randoseru(caps, ells, fr, y_off)

    # --- 4. Puffy White Long-Sleeve Arms & Expressive Hands ---
    hand_worlds = []
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, is_pt = _resolve_arm_pose_t(spec, side, out_k, t, sh_y=1.16, sh_x=0.175)
        sh_w = fr.pt(sh_l[0], sh_l[1] + y_off, sh_l[2])
        el_w = fr.pt(el_l[0], el_l[1] + y_off, el_l[2])
        hn_w = fr.pt(hn_l[0], hn_l[1] + y_off, hn_l[2])
        _add_cap(caps, sh_w, el_w, 0.056 * sc, blouse_col, r1=0.062 * sc, c1=blouse_sh, spec=0.10)
        _add_cap(caps, el_w, hn_w, 0.062 * sc, blouse_col, r1=0.044 * sc, c1=blouse_sh, spec=0.10)
        _add_ell(ells, hn_w, 0.042 * sc, gt["skin"], spec=0.08)
        if is_pt:
            fdx, fdy, fdz = hn_w[0] - el_w[0], hn_w[1] - el_w[1], hn_w[2] - el_w[2]
            fn = math.sqrt(fdx * fdx + fdy * fdy + fdz * fdz)
            s_f = (0.095 * sc) / (fn if fn > 1e-4 else 1e-4)
            f_tip = (hn_w[0] + fdx * s_f, hn_w[1] + fdy * s_f, hn_w[2] + fdz * s_f)
            _add_cap(caps, hn_w, f_tip, 0.018 * sc, gt["skin"], r1=0.013 * sc, spec=0.08)
        hand_worlds.append(hn_w)

    # --- 6. Flowing Wavy Sky-Cyan Hair Cascading Loosely Down Back & Shoulders ---
    wind_back = -0.22 if out_k in ("snow", "winter", "kart", "racer") else -0.04
    strands = (
        ((-0.19, -0.09, 0.44, -0.14), (0.00, -0.19, 0.48, 0.00), (0.19, -0.09, 0.44, 0.14))
        if fast
        else (
            (-0.20, -0.08, 0.44, -0.14),
            (-0.11, -0.17, 0.47, -0.05),
            (0.00, -0.20, 0.49, 0.00),
            (0.11, -0.17, 0.47, 0.05),
            (0.20, -0.08, 0.44, 0.14),
        )
    )
    hsw = float(hair_sway)
    for idx_s, (sx, z_root, len_y, flare_x) in enumerate(strands):
        sw = hsw + 0.045 * math.sin(t * 3.0 + idx_s * 0.85)
        h0 = fr.pt(sx, head_y + 0.06, z_root)
        h2 = fr.pt(sx * 1.18 + flare_x + sw * 0.48, head_y - len_y, z_root - 0.04 + wind_back * 1.25)
        if fast:
            _add_cap(caps, h0, h2, 0.105 * sc, gt["hair"], r1=0.052 * sc, c1=gt["hair_sh"], spec=0.20)
        else:
            h1 = fr.pt(sx * 1.12 + sw * 0.22, head_y - len_y * 0.48, z_root - 0.05 + wind_back * 0.55)
            c_top = gt["hair_hi"] if idx_s in (1, 3) else gt["hair"]
            _add_cap(caps, h0, h1, 0.082 * sc, c_top, r1=0.086 * sc, c1=gt["hair"], spec=0.22)
            _add_cap(caps, h1, h2, 0.082 * sc, gt["hair"], r1=0.042 * sc, c1=gt["hair_sh"], spec=0.20)

    # --- 7. Deep Navy Beret + Tiny Top Nib ---
    R_beret = R @ _R_BERET_LOCAL
    _add_ell(ells, fr.pt(0.01, head_y + 0.175, -0.025), (0.285 * sc, 0.075 * sc, 0.265 * sc), gt["white"], rot=R_beret, spec=0.10)
    _add_ell(
        ells, fr.pt(0.015, head_y + 0.205, -0.055), (0.335 * sc, 0.135 * sc, 0.315 * sc),
        gt["beret"], rot=R_beret, spec=0.16, rim_col=gt["beret_hi"], rim_str=0.20,
    )
    _add_ell(ells, fr.pt(0.03, head_y + 0.325, -0.105), (0.030 * sc, 0.034 * sc, 0.030 * sc), gt["navy_dark"])

    # --- 8. Optional Headphones / Goggles ---
    if headphones:
        _append_headphones(caps, ells, fr, head_y, gt["navy_dark"], gt["accent"])
    if goggles:
        _append_goggles(caps, ells, fr, head_y, gt["navy_dark"], gt["accent"])

    # Flush ALL batched capsules & ellipsoids in 2 vectorized passes!
    draw_capsules_batch(fb, cam, caps, light_dir=ldir, point_lights=clights)
    draw_ellipsoids_batch(fb, cam, ells, light_dir=ldir, point_lights=clights)

    # Textured ellipsoids (anime head + 4-color Google G badge)
    draw_ellipsoid_3d(
        fb, cam, fr.pt(0.0, head_y, 0.0), (0.255 * sc, 0.242 * sc, 0.240 * sc), GEMMA["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights,
        spec=0.08, surface_fn=_make_gemma_head_shader(expr),
        rim_color=GEMMA["hair_hi"], rim_strength=0.14,
    )
    R_badge = R @ _R_BADGE_LOCAL
    draw_ellipsoid_3d(
        fb, cam, fr.pt(-0.235, head_y + 0.145, 0.175), (0.088 * sc, 0.088 * sc, 0.032 * sc), GEMMA["white"], rot=R_badge,
        mat_id=MAT_GLOW, light_dir=ldir, point_lights=clights,
        spec=0.35, surface_fn=_G_BADGE_SHADER,
    )

    if glowstick is not None and glowstick is not False:
        _draw_glowstick(fb, cam, hand_worlds[1], R, sc, glowstick)


# -----------------------------------------------------------------------------
# Neon-chan 3D (Refined Matching Anime Proportions & Sleek Flowing Hair!)
# -----------------------------------------------------------------------------
def draw_neon_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    scale: float = 1.0,
    outfit: str = "street",
    expr: str = "idle",
    arm_l=None,
    arm_r=None,
    head_bob: float = 0.0,
    hair_sway: float = 0.0,
    light_dir=(0.45, 0.78, 0.43),
    point_lights=(),
    goggles: bool = False,
    glowstick=None,
    t: float = 0.0,
    seated: bool = False,
    lod: int = 1,
) -> None:
    """Draw sleek anime-proportioned Neon-chan in 3D: cascading layered indigo
    hair + glowing electric cyan & hot magenta ribbons, half-lidded luminous
    cyan eyes, midnight streetwear jacket with glowing cyan/magenta lapels."""
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    out_k = (outfit or "street").strip().lower()
    is_seated = bool(seated) or out_k in ("kart", "racer")
    y_off = -0.34 if is_seated else 0.0
    fr = _LocalFrame(p, R, sc)

    mid_pt = fr.pt(0.0, 1.08 + y_off, 0.0)
    _, _, z_mid = cam._pt_to_cam(mid_pt[0], mid_pt[1], mid_pt[2])
    if z_mid <= cam._fnear or z_mid > 125.0:
        return

    ldir = normalize3(light_dir)
    clights = _compile_point_lights(point_lights)
    fast = int(lod) <= 0
    head_y = 1.47 + y_off + float(head_bob)
    neck_y = 1.26 + y_off + float(head_bob) * 0.4
    nt = _NEON_T

    caps = []
    ells = []

    # --- 1. Sleek Legs & Midnight Boots with Cyan/Pink Glowing Trim ---
    if not is_seated:
        stance_w = 0.13 if out_k in ("snow", "winter") else 0.095
        knee_z = 0.07 if out_k in ("snow", "winter") else 0.01
        for sx in (-1.0, 1.0):
            hip = fr.pt(sx * stance_w, 0.70 + y_off, 0.0)
            ankle = fr.pt(sx * (stance_w + 0.01), 0.08 + y_off, 0.01)
            sole_col = nt["cyan"] if sx < 0 else nt["pink"]
            if fast:
                _add_cap(caps, hip, ankle, 0.056 * sc, nt["jacket"], r1=0.048 * sc, c1=sole_col, spec=0.20)
            else:
                knee = fr.pt(sx * (stance_w + 0.01), 0.37 + y_off, knee_z)
                _add_cap(caps, hip, knee, 0.058 * sc, nt["jacket"], r1=0.049 * sc, spec=0.15)
                _add_cap(caps, knee, ankle, 0.050 * sc, nt["outline"], r1=0.048 * sc, spec=0.35)
                _add_ell(
                    ells, fr.pt(sx * (stance_w + 0.01), 0.045 + y_off, 0.07),
                    (0.055 * sc, 0.040 * sc, 0.092 * sc), sole_col, rot=R, mat_id=MAT_GLOW, emissive=0.40,
                )
    else:
        for sx in (-1.0, 1.0):
            _add_cap(
                caps, fr.pt(sx * 0.10, 0.70 + y_off, 0.02), fr.pt(sx * 0.11, 0.66 + y_off, 0.29),
                0.056 * sc, nt["jacket"], r1=0.050 * sc, spec=0.18,
            )

    # --- 2. Pleated Midnight Skirt + Sleek Tech-Streetwear Jacket ---
    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc,
        y_bot=0.61 + y_off, y_top=0.98 + y_off, r_bot=0.255, r_top=0.135,
        base_col=NEON["jacket_hi"], dark_col=NEON["skirt"], stripe_col=NEON["cyan"],
        ldir=ldir, point_lights=clights,
    )
    _add_cap(
        caps, fr.pt(0.0, 0.98 + y_off, 0.0), fr.pt(0.0, 1.23 + y_off, 0.0),
        0.130 * sc, nt["jacket"], r1=0.150 * sc, c1=nt["jacket_hi"], spec=0.22,
    )
    _add_cap(caps, fr.pt(-0.115, 1.23 + y_off, 0.095), fr.pt(-0.025, 1.02 + y_off, 0.148), 0.024 * sc, nt["cyan"], mat_id=MAT_GLOW, emissive=0.58)
    _add_cap(caps, fr.pt(0.115, 1.23 + y_off, 0.095), fr.pt(0.025, 1.02 + y_off, 0.148), 0.024 * sc, nt["pink"], mat_id=MAT_GLOW, emissive=0.58)
    _add_cap(caps, fr.pt(0.0, 1.23 + y_off, 0.0), fr.pt(0.0, head_y - 0.14, 0.0), 0.050 * sc, nt["skin_sh"], spec=0.06)

    if out_k in ("snow", "winter", "campfire", "cozy"):
        _append_scarf(caps, ells, fr, neck_y, nt["cyan"], nt["pink"], hair_sway, t)

    # --- 3. Sleek Arms ---
    hand_worlds = []
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, is_pt = _resolve_arm_pose_t(spec, side, out_k, t, sh_y=1.20, sh_x=0.175)
        sh_w = fr.pt(sh_l[0], sh_l[1] + y_off, sh_l[2])
        el_w = fr.pt(el_l[0], el_l[1] + y_off, el_l[2])
        hn_w = fr.pt(hn_l[0], hn_l[1] + y_off, hn_l[2])
        cuff = nt["cyan"] if side < 0 else nt["pink"]
        _add_cap(caps, sh_w, el_w, 0.050 * sc, nt["jacket_hi"], r1=0.045 * sc, spec=0.18)
        _add_cap(caps, el_w, hn_w, 0.044 * sc, nt["jacket"], r1=0.039 * sc, c1=cuff, spec=0.22)
        _add_ell(ells, hn_w, 0.040 * sc, nt["skin"], spec=0.08)
        if is_pt:
            fdx, fdy, fdz = hn_w[0] - el_w[0], hn_w[1] - el_w[1], hn_w[2] - el_w[2]
            fn = math.sqrt(fdx * fdx + fdy * fdy + fdz * fdz)
            s_f = (0.09 * sc) / (fn if fn > 1e-4 else 1e-4)
            f_tip = (hn_w[0] + fdx * s_f, hn_w[1] + fdy * s_f, hn_w[2] + fdz * s_f)
            _add_cap(caps, hn_w, f_tip, 0.017 * sc, nt["skin"], r1=0.012 * sc, spec=0.08)
        hand_worlds.append(hn_w)

    # --- 5. Sleek Flowing Layered Midnight-Indigo Hair + Glowing Cyan & Magenta Ribbons ---
    wind_back = -0.22 if out_k in ("snow", "winter", "kart", "racer") else -0.05
    n_strands = (
        ((-0.18, -0.09, 0.62, -0.10), (0.00, -0.19, 0.70, 0.00), (0.18, -0.09, 0.62, 0.10))
        if fast
        else (
            (-0.19, -0.09, 0.62, -0.10),
            (-0.10, -0.17, 0.68, -0.04),
            (0.00, -0.20, 0.72, 0.00),
            (0.10, -0.17, 0.68, 0.04),
            (0.19, -0.09, 0.62, 0.10),
        )
    )
    hsw = float(hair_sway)
    for idx_s, (sx, z_root, len_y, flare_x) in enumerate(n_strands):
        sw = hsw + 0.045 * math.sin(t * 2.8 + idx_s * 0.8)
        h0 = fr.pt(sx, head_y + 0.04, z_root)
        h2 = fr.pt(sx * 1.14 + flare_x + sw * 0.50, head_y - len_y, z_root - 0.03 + wind_back * 1.3)
        if fast:
            _add_cap(caps, h0, h2, 0.095 * sc, nt["hair"], r1=0.044 * sc, c1=nt["hair_dark"], spec=0.20)
        else:
            h1 = fr.pt(sx * 1.08 + sw * 0.22, head_y - len_y * 0.48, z_root - 0.04 + wind_back * 0.6)
            c_top = nt["hair_hi"] if idx_s in (1, 3) else nt["hair"]
            _add_cap(caps, h0, h1, 0.075 * sc, c_top, r1=0.072 * sc, c1=nt["hair"], spec=0.22)
            _add_cap(caps, h1, h2, 0.070 * sc, nt["hair"], r1=0.034 * sc, c1=nt["hair_dark"], spec=0.20)

    for sx, rcol, rcol_hi in ((-1.0, nt["cyan"], nt["cyan_hi"]), (1.0, nt["pink"], nt["pink_hi"])):
        sw = hsw + 0.06 * math.sin(t * 3.4 + sx * 1.2)
        r0 = fr.pt(sx * 0.25, head_y + 0.05, -0.04)
        r2 = fr.pt(sx * 0.32 + sw * 0.48, head_y - 0.58, -0.12 + wind_back * 1.2)
        if fast:
            _add_cap(caps, r0, r2, 0.044 * sc, rcol_hi, r1=0.024 * sc, c1=rcol, mat_id=MAT_GLOW, emissive=0.55)
        else:
            r1 = fr.pt(sx * 0.29 + sw * 0.22, head_y - 0.26, -0.09 + wind_back * 0.55)
            _add_cap(caps, r0, r1, 0.044 * sc, rcol_hi, r1=0.040 * sc, c1=rcol, mat_id=MAT_GLOW, emissive=0.55)
            _add_cap(caps, r1, r2, 0.038 * sc, rcol, r1=0.020 * sc, c1=rcol_hi, mat_id=MAT_GLOW, emissive=0.55)

    # Dual cyan+magenta temple hair-clip
    _add_ell(ells, fr.pt(0.19, head_y + 0.14, 0.17), 0.040 * sc, nt["cyan_hi"], mat_id=MAT_GLOW, emissive=0.6)
    _add_ell(ells, fr.pt(0.24, head_y + 0.10, 0.14), 0.042 * sc, nt["pink"], mat_id=MAT_GLOW, emissive=0.6)

    if goggles:
        _append_goggles(caps, ells, fr, head_y, nt["jacket"], nt["pink"])

    draw_capsules_batch(fb, cam, caps, light_dir=ldir, point_lights=clights)
    draw_ellipsoids_batch(fb, cam, ells, light_dir=ldir, point_lights=clights)

    # --- 4. Refined Anime Head ---
    draw_ellipsoid_3d(
        fb, cam, fr.pt(0.0, head_y, 0.0), (0.250 * sc, 0.242 * sc, 0.240 * sc), NEON["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights,
        spec=0.09, surface_fn=_make_neon_head_shader(expr),
        rim_color=NEON["cyan"], rim_strength=0.18,
    )

    if glowstick is not None and glowstick is not False:
        _draw_glowstick(fb, cam, hand_worlds[1], R, sc, NEON["pink"] if glowstick is True else glowstick)


# -----------------------------------------------------------------------------
# Claude 3D — Radiant 11-ray terracotta starburst + optional expressive stick body!
# -----------------------------------------------------------------------------
def _init_claude_rays():
    """Exact ray distribution matching `claude.toml` (rays=11, seed=5, rotation=0.35)."""
    rays = 11
    rs = np.random.default_rng(5)
    ang = (np.arange(rays) / rays * 2.0 * math.pi + rs.uniform(-0.12, 0.12, rays) + 0.35).astype(F32)
    rlen = rs.uniform(0.82, 1.02, rays).astype(F32)
    ph = rs.uniform(0.0, 2.0 * math.pi, rays).astype(F32)
    ztilt = np.array([((-1) ** i) * 0.24 for i in range(rays)], F32)
    # Precompute plain Python tuples of (cos_a, sin_a, ztilt, len, ph, inv_norm)
    pre = []
    for i in range(rays):
        a = float(ang[i])
        ca, sa = math.cos(a), math.sin(a)
        zt = float(ztilt[i])
        inv_n = 1.0 / math.sqrt(1.0 + zt * zt)
        pre.append((ca * inv_n, sa * inv_n, zt * inv_n, float(rlen[i]) * 0.62, float(ph[i])))
    return ang, rlen, ph, ztilt, tuple(pre)


_CLAUDE_ANG, _CLAUDE_LEN, _CLAUDE_PH, _CLAUDE_ZTILT, _CLAUDE_RAYS_PRE = _init_claude_rays()


@functools.lru_cache(maxsize=32)
def _make_claude_face_shader(expr: str):
    """Cute dark-espresso mascot expressions right on Claude's luminous `#ffe2d2` core!"""
    core = CLAUDE["core"]
    dark = CLAUDE["eye_dark"]
    w = CLAUDE["white"]
    w_em = w * F32(0.55)
    ex_k = (expr or "idle").strip().lower()

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        out[:] = core
        em = np.zeros((n, 3), F32)
        front = lz > F32(0.32)
        if not front.any():
            return out, em

        fi = front.nonzero()[0]
        flx, fly = lx[fi], ly[fi]
        fout = out[fi]
        fem = em[fi]
        ey = fly - F32(0.08)

        for sx in (-0.34, 0.34):
            ex = flx - F32(sx)
            if ex_k in ("happy", "hype"):
                arc = (np.abs(ex) < F32(0.18)) & (np.abs(ey - (F32(0.06) - F32(2.4) * ex * ex)) < F32(0.055))
                if arc.any():
                    fout[arc] = dark
            elif ex_k == "sweat":
                sgn = F32(1.0) if sx < 0 else F32(-1.0)
                s_ex = F32(0.75) * sgn * ex
                sq = (np.abs(ex) < F32(0.16)) & (
                    (np.abs(ey - (F32(0.01) - s_ex)) < F32(0.048))
                    | (np.abs(ey - (F32(-0.01) + s_ex)) < F32(0.048))
                )
                if sq.any():
                    fout[sq] = dark
            elif ex_k == "panic":
                exn = ex * F32(1.0 / 0.18)
                eyn = ey * F32(1.0 / 0.20)
                r2 = exn * exn + eyn * eyn
                ring = r2 < F32(1.0)
                if ring.any():
                    fout[ring] = w
                rim_pin = ((r2 >= F32(0.68)) & (r2 < F32(1.05))) | (r2 < F32(0.18))
                if rim_pin.any():
                    fout[rim_pin] = dark
            elif ex_k == "awe":
                exn = ex * F32(1.0 / 0.15)
                eyn = ey * F32(1.0 / 0.18)
                eye = (exn * exn + eyn * eyn) < F32(1.0)
                if eye.any():
                    ei = eye.nonzero()[0]
                    fout[ei] = dark
                    e_ex, e_ey = ex[ei], ey[ei]
                    dx1, dy1 = e_ex + F32(0.045), e_ey - F32(0.055)
                    dx2, dy2 = e_ex - F32(0.045), e_ey + F32(0.045)
                    sp = ((dx1 * dx1 + dy1 * dy1) < F32(0.055 * 0.055)) | ((dx2 * dx2 + dy2 * dy2) < F32(0.035 * 0.035))
                    if sp.any():
                        fout[ei[sp]] = w
                        fem[ei[sp]] = w_em
            else:
                exn = ex * F32(1.0 / 0.13)
                eyn = ey * F32(1.0 / 0.16)
                eye = (exn * exn + eyn * eyn) < F32(1.0)
                if ex_k in ("focused", "determined", "drive"):
                    brow = (np.abs(ex) < F32(0.18)) & (
                        np.abs(ey - (F32(0.18) - F32(0.55 * (sx / 0.34)) * ex)) < F32(0.045)
                    )
                    if brow.any():
                        fout[brow] = dark
                if eye.any():
                    ei = eye.nonzero()[0]
                    fout[ei] = dark
                    dx1 = ex[ei] + F32(0.04)
                    dy1 = ey[ei] - F32(0.05)
                    sp = (dx1 * dx1 + dy1 * dy1) < F32(0.045 * 0.045)
                    if sp.any():
                        fout[ei[sp]] = w

        mx = flx
        my = fly + F32(0.28)
        if ex_k == "panic":
            mxn = mx * F32(1.0 / 0.16)
            myn = my * F32(1.0 / 0.18)
            om = (mxn * mxn + myn * myn) < F32(1.0)
            if om.any():
                fout[om] = dark
        elif ex_k == "sweat":
            sq_m = (np.abs(mx) < F32(0.22)) & (np.abs(my - F32(0.045) * np.sin(mx * F32(28.0))) < F32(0.042))
            if sq_m.any():
                fout[sq_m] = dark
        elif ex_k == "awe":
            mxn = mx * F32(1.0 / 0.085)
            myn = my * F32(1.0 / 0.095)
            om = (mxn * mxn + myn * myn) < F32(1.0)
            if om.any():
                fout[om] = dark
        elif ex_k in ("focused", "determined"):
            grit = (np.abs(mx) < F32(0.18)) & (np.abs(my) < F32(0.042))
            if grit.any():
                fout[grit] = dark
        else:
            mxn = mx * F32(1.0 / 0.18)
            sm = (np.abs(mx) < F32(0.18)) & (np.abs(my - F32(0.05) * (mxn * mxn) + F32(0.02)) < F32(0.042))
            if sm.any():
                fout[sm] = dark

        out[fi] = fout
        em[fi] = fem
        return out, em

    return surface_fn


def _resolve_claude_arm_t(spec, side: int, t: float, sh_y: float):
    """Zero-allocation Claude stick-arm resolver returning plain 3-tuples `(sh, elb, hnd, stick_dir)`."""
    sx0, sy0 = side * 0.14, sh_y
    sh = (sx0, sy0, 0.0)
    if spec is None:
        spec = "bob"
    if isinstance(spec, str):
        s = spec.lower()
        if s == "drum_up":
            ex, ey, ez = sx0 + side * 0.16, sy0 + 0.05, 0.16
            return sh, (ex, ey, ez), (ex - side * 0.02, ey + 0.24, ez + 0.16), (-side * 0.10, 0.28, 0.45)
        if s == "drum_hit":
            ex, ey, ez = sx0 + side * 0.14, sy0 - 0.10, 0.20
            return sh, (ex, ey, ez), (ex - side * 0.05, ey - 0.10, ez + 0.24), (-side * 0.12, -0.14, 0.48)
        if s == "drum_wide":
            ex, ey, ez = sx0 + side * 0.26, sy0 + 0.06, 0.14
            return sh, (ex, ey, ez), (ex + side * 0.18, ey + 0.10, ez + 0.20), (side * 0.22, 0.02, 0.44)
        if s == "panic":
            fl = math.sin(t * 24.0 + side * 2.2)
            ex, ey, ez = sx0 + side * 0.20, sy0 + 0.04 + 0.10 * fl, 0.18
            return sh, (ex, ey, ez), (ex + side * 0.06 * fl, ey + 0.12 + 0.20 * fl, ez + 0.20), (side * 0.08 * fl, 0.18 * fl, 0.48)
        if s == "steer":
            ex, ey, ez = sx0 + side * 0.07, sy0 - 0.06, 0.20
            return sh, (ex, ey, ez), (ex - side * 0.04, ey + 0.02, ez + 0.22), (0.0, 0.0, 0.3)
        if s == "wave":
            sw = 0.12 * math.sin(t * 7.5 + side)
            ex, ey, ez = sx0 + side * 0.18, sy0 + 0.12, 0.10
            return sh, (ex, ey, ez), (ex + side * (0.06 + sw), ey + 0.22, ez + 0.08), (0.0, 0.3, 0.2)
        if s == "toast":
            bob = 0.045 * math.sin(t * 5.6 + side * 0.6)
            ex, ey, ez = sx0 + side * 0.12, sy0 - 0.04 + bob * 0.4, 0.18
            return sh, (ex, ey, ez), (ex - side * 0.06, ey + 0.18 + bob, ez + 0.16), (0.0, 0.25, 0.20)
        if s == "hold_gift":
            bob = 0.028 * math.sin(t * 6.2)
            return sh, (sx0 + side * 0.10, sy0 - 0.14 + bob * 0.5, 0.15), (side * 0.13, sh_y - 0.14 + bob, 0.30), (0.0, 0.0, 0.25)
        if s == "reach_up":
            sw = 0.04 * math.sin(t * 3.8 + side)
            ex, ey, ez = sx0 + side * 0.13, sy0 + 0.18, 0.14
            return sh, (ex, ey, ez), (ex - side * 0.02 + sw, ey + 0.24, ez + 0.15), (0.0, 0.35, 0.25)
        if s == "clasp":
            breathe = 0.014 * math.sin(t * 2.2)
            return sh, (sx0 + side * 0.10, sy0 - 0.15, 0.13), (side * 0.03, sh_y - 0.14 + breathe, 0.24), (0.0, 0.0, 0.20)
        if s == "tangled":
            wob = math.sin(t * 8.5 + side * 1.9)
            ex, ey, ez = sx0 + side * (0.22 + 0.05 * wob), sy0 + 0.06 + 0.08 * wob, 0.14
            return sh, (ex, ey, ez), (ex + side * (0.14 - 0.06 * wob), ey + 0.10 - 0.10 * wob, ez + 0.14 + 0.06 * wob), (side * 0.2, 0.15 * wob, 0.30)
        if s == "bat_paw":
            ph = t * 7.8 + (0.0 if side < 0 else math.pi)
            ex, ey, ez = sx0 + side * 0.14, sy0 - 0.04, 0.17
            return sh, (ex, ey, ez), (ex + side * 0.05 + 0.10 * math.sin(ph), ey + 0.06 - 0.06 * abs(math.sin(ph)), ez + 0.18), (0.0, 0.0, 0.30)
        bob = 0.07 * math.sin(t * 5.2 + side * 1.4)
        ex, ey, ez = sx0 + side * 0.14, sy0 - 0.12 + bob * 0.5, 0.12
        return sh, (ex, ey, ez), (ex + side * 0.04, ey - 0.02 + bob, ez + 0.18), (0.0, 0.1, 0.35)

    pitch = float(spec[0]) if len(spec) >= 1 else 0.0
    spread = float(spec[1]) if len(spec) >= 2 else 0.30
    bend = float(spec[2]) if len(spec) >= 3 else 0.40
    cs, ss = math.cos(spread), math.sin(spread)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ex = sx0 + 0.24 * (side * ss)
    ey = sy0 + 0.24 * (-cp * cs)
    ez = 0.24 * (sp * cs)
    p2 = pitch + bend
    s2 = max(0.0, spread - 0.12)
    cs2, ss2 = math.cos(s2), math.sin(s2)
    cp2, sp2 = math.cos(p2), math.sin(p2)
    fx, fy, fz = side * ss2, -cp2 * cs2, sp2 * cs2
    return sh, (ex, ey, ez), (ex + 0.23 * fx, ey + 0.23 * fy, ez + 0.23 * fz), (fx * 0.45, fy * 0.45, fz * 0.45)


def draw_claude_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    scale: float = 1.0,
    pulse: float = 0.0,
    energy: float = 0.5,
    light_dir=(0.45, 0.78, 0.43),
    t: float = 0.0,
    visor: bool = False,
    expr: str = "idle",
    pitch: float = 0.0,
    roll: float = 0.0,
    stick_body: bool = False,
    seated: bool = False,
    arm_l=None,
    arm_r=None,
    drumsticks: bool = False,
    sweat: float = 0.0,
    point_lights=(),
    lod: int = 1,
) -> None:
    """Draw Claude's radiant 3D 11-ray terracotta starburst (`#ffe2d2` -> `#d97757` -> `#a5503a`),
    optionally with a charming articulated stick body, legs, drumsticks, and comic sweat drops!"""
    base_pos = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    fr = _LocalFrame(base_pos, R, sc)
    fast = int(lod) <= 0

    if stick_body:
        head_y = 1.06 if seated else 1.38
        cen = fr.pt(0.0, head_y, 0.0)
        head_sc = sc * 0.76
    else:
        head_y = 0.0
        cen = (fr.px, fr.py, fr.pz)
        head_sc = sc

    xc, yc, depth = cam._pt_to_cam(cen[0], cen[1], cen[2])
    if depth <= cam._fnear or depth > 130.0:
        return
    sx = cam._fcx + cam._ff * xc / depth
    sy = cam._fcy - cam._ff * yc / depth

    ldir = normalize3(light_dir)
    clights = _compile_point_lights(point_lights)
    en = max(0.0, min(1.5, float(energy)))
    pu = max(0.0, min(1.5, float(pulse)))
    breathe = 1.0 + 0.05 * math.sin(t * 2.4) + 0.12 * pu
    spin = 0.32 * t + 0.22 * math.sin(t * 0.7)
    em_boost = 0.55 + 0.35 * en + 0.42 * pu
    ct = _CLAUDE_T

    caps = []
    ells = []
    ghost_lines = []

    # --- Optional Charming Stick Body, Legs, Arms & Drumsticks ---
    if stick_body:
        pelvis_y = 0.48 if seated else 0.64
        sh_y = head_y - 0.28
        pelvis = fr.pt(0.0, pelvis_y, 0.0)
        neck_top = fr.pt(0.0, head_y - 0.12, 0.0)

        _add_cap(caps, pelvis, neck_top, 0.040 * sc, ct["stick"], r1=0.036 * sc, c1=ct["stick_hi"], spec=0.25)
        _add_cap(caps, fr.pt(-0.10, pelvis_y, 0.01), fr.pt(0.10, pelvis_y, 0.01), 0.034 * sc, ct["stick"], spec=0.22)
        _add_cap(caps, fr.pt(-0.14, sh_y, 0.0), fr.pt(0.14, sh_y, 0.0), 0.032 * sc, ct["stick"], spec=0.25)

        if seated:
            for side in (-1.0, 1.0):
                kick_pump = (0.09 * pu) if side > 0 else (0.04 * math.sin(t * 8.0))
                hip = fr.pt(side * 0.10, pelvis_y, 0.02)
                knee = fr.pt(side * 0.18, pelvis_y + 0.03 + kick_pump * 0.4, 0.30)
                foot = fr.pt(side * 0.18, 0.07 + kick_pump, 0.36)
                _add_cap(caps, hip, knee, 0.034 * sc, ct["stick"], spec=0.20)
                _add_cap(caps, knee, foot, 0.030 * sc, ct["stick"], spec=0.20)
                fo = fr.vec(0.0, -0.02, 0.05)
                _add_ell(ells, (foot[0] + fo[0], foot[1] + fo[1], foot[2] + fo[2]), (0.042 * sc, 0.030 * sc, 0.068 * sc), ct["edge"], rot=R, spec=0.28)
        else:
            for side in (-1.0, 1.0):
                hip = fr.pt(side * 0.08, pelvis_y, 0.0)
                foot = fr.pt(side * 0.11, 0.05, 0.02)
                if fast:
                    _add_cap(caps, hip, foot, 0.032 * sc, ct["stick"], c1=ct["edge"], spec=0.20)
                else:
                    knee = fr.pt(side * 0.10, 0.34, 0.03)
                    _add_cap(caps, hip, knee, 0.034 * sc, ct["stick"], spec=0.20)
                    _add_cap(caps, knee, foot, 0.030 * sc, ct["stick"], spec=0.20)
                    fo = fr.vec(0.0, -0.01, 0.04)
                    _add_ell(ells, (foot[0] + fo[0], foot[1] + fo[1], foot[2] + fo[2]), (0.040 * sc, 0.028 * sc, 0.065 * sc), ct["edge"], rot=R, spec=0.28)

        is_fast_drum = en > 0.65 or (expr and expr.lower() in ("panic", "sweat"))
        for side, spec in ((-1, arm_l), (1, arm_r)):
            sh_l, el_l, hn_l, st_dir = _resolve_claude_arm_t(spec, side, t, sh_y)
            sh_w = fr.pt(sh_l[0], sh_l[1], sh_l[2])
            el_w = fr.pt(el_l[0], el_l[1], el_l[2])
            hn_w = fr.pt(hn_l[0], hn_l[1], hn_l[2])
            _add_cap(caps, sh_w, el_w, 0.030 * sc, ct["stick"], c1=ct["stick_hi"], spec=0.22)
            _add_cap(caps, el_w, hn_w, 0.027 * sc, ct["stick_hi"], c1=ct["edge"], spec=0.22)
            _add_ell(ells, hn_w, 0.038 * sc, ct["color"], spec=0.25, emissive=0.18)
            if drumsticks:
                sv = fr.vec(st_dir[0], st_dir[1], st_dir[2])
                tip = (hn_w[0] + sv[0], hn_w[1] + sv[1], hn_w[2] + sv[2])
                butt = (hn_w[0] - 0.22 * sv[0], hn_w[1] - 0.22 * sv[1], hn_w[2] - 0.22 * sv[2])
                _add_cap(caps, butt, tip, 0.016 * sc, ct["wood"], r1=0.010 * sc, c1=ct["wood_tip"], spec=0.35, emissive=0.12)
                _add_ell(ells, tip, 0.018 * sc, ct["wood_tip"], mat_id=MAT_GLOW, emissive=0.25)
                if is_fast_drum:
                    gv = fr.vec(st_dir[0], st_dir[1] + 0.16, st_dir[2] - 0.05)
                    ghost_lines.append((hn_w, (hn_w[0] + gv[0], hn_w[1] + gv[1], hn_w[2] + gv[2])))

    # --- 1. Soft Warm Radial Aura ---
    aura_r = (0.74 * head_sc * breathe) * cam._ff / max(depth, cam._fnear)
    aura_s = 0.30 + 0.24 * en + 0.24 * pu
    fb.get_stamper().soft_splat(
        fb, sx, sy, depth + 0.18 * head_sc, aura_r,
        (ct["color"][0] * aura_s, ct["color"][1] * aura_s, ct["color"][2] * aura_s),
        additive=True, mat_id=MAT_GLOW,
    )

    # --- 2 & 3. Central Core + Eleven Sculpted 3D Tapered Terracotta Rays ---
    ex_k = (expr or "idle").strip().lower()
    use_core_face = (not visor) and (stick_body or ex_k in ("focused", "sweat", "panic", "happy", "hype", "awe"))
    core_r = (0.24 if use_core_face else 0.21) * head_sc * breathe
    if not use_core_face:
        _add_ell(ells, cen, core_r, ct["core"], rot=R, mat_id=MAT_GLOW, spec=0.22, emissive=em_boost * 0.92)

    # Local head frame centered at `cen` with scale `head_sc`
    hfr = _LocalFrame(cen, R, head_sc)
    c_spin, s_spin = math.cos(spin), math.sin(spin)
    r_in_sc = core_r * 0.62 / head_sc
    ray_r0 = 0.072 * head_sc * breathe
    ray_r1 = 0.024 * head_sc
    ray_em = em_boost * 0.68
    cx_c, cy_c, cz_c = cen
    for ca_n, sa_n, lz_n, base_len, ph in _CLAUDE_RAYS_PRE:
        lx = ca_n * c_spin - sa_n * s_spin
        ly = ca_n * s_spin + sa_n * c_spin
        vx, vy, vz = hfr.vec(lx, ly, lz_n)
        ray_l = base_len * breathe * (1.0 + 0.06 * math.sin(t * 5.0 + ph))
        p_in = (cx_c + vx * r_in_sc, cy_c + vy * r_in_sc, cz_c + vz * r_in_sc)
        p_out = (cx_c + vx * ray_l, cy_c + vy * ray_l, cz_c + vz * ray_l)
        _add_cap(caps, p_in, p_out, ray_r0, ct["color"], r1=ray_r1, c1=ct["edge"], mat_id=MAT_GLOW, spec=0.20, emissive=ray_em)

    # Side-angle depth rays
    dcx, dcy, dcz = cam._px - cx_c, cam._py - cy_c, cam._pz - cz_c
    dcn = math.sqrt(dcx * dcx + dcy * dcy + dcz * dcz)
    view_z = abs((dcx * float(R[0, 2]) + dcy * float(R[1, 2]) + dcz * float(R[2, 2])) / (dcn if dcn > 1e-4 else 1e-4))
    if not fast and view_z < 0.72 and not visor:
        dz_len = 0.38 * breathe
        for sz in (-1.0, 1.0):
            p_out = hfr.pt(0.0, 0.0, sz * dz_len)
            _add_cap(caps, cen, p_out, 0.064 * head_sc * breathe, ct["core"], r1=0.024 * head_sc, c1=ct["color"], mat_id=MAT_GLOW, emissive=em_boost * 0.75)

    # --- 4. Optional Kart/Snowboard Visor ---
    if visor:
        _add_ell(ells, hfr.pt(0.0, 0.02 * 0.18, 0.18), (0.17 * head_sc, 0.075 * head_sc, 0.06 * head_sc), ct["visor"], rot=R, spec=0.85)
        for ex in (-0.065, 0.065):
            _add_ell(ells, hfr.pt(ex, 0.02, 0.225), (0.032 * head_sc, 0.038 * head_sc, 0.025 * head_sc), ct["white"], rot=R, mat_id=MAT_GLOW, emissive=0.95)

    # --- 5. Comic Flying Anime Sweat Drops (`sweat > 0.0`) ---
    sw_lvl = max(0.0, min(1.5, float(sweat)))
    if sw_lvl > 0.05:
        n_drops = 3 if sw_lvl > 0.7 else (2 if sw_lvl > 0.35 else 1)
        for di in range(n_drops):
            ph = (t * 2.4 + di * 0.37) % 1.0
            side_d = -1.0 if di % 2 == 0 else 1.0
            dx = side_d * (0.36 + 0.32 * ph)
            dy = 0.28 + 0.26 * ph - 0.42 * ph * ph
            dz = 0.14
            dp = hfr.pt(dx, dy, dz)
            dr = (0.052 + 0.018 * sw_lvl) * head_sc * (1.0 - 0.35 * ph)
            tail = hfr.pt(dx - side_d * 0.07, dy + 0.06, dz)
            _add_cap(caps, tail, dp, dr * 0.45, ct["white"], r1=dr, c1=ct["sweat"], mat_id=MAT_GLOW, emissive=0.65, spec=0.8)

    # Flush batched capsules & ellipsoids!
    draw_capsules_batch(fb, cam, caps, light_dir=ldir, point_lights=clights)
    draw_ellipsoids_batch(fb, cam, ells, light_dir=ldir, point_lights=clights)

    if use_core_face:
        draw_ellipsoid_3d(
            fb, cam, cen, core_r, CLAUDE["core"], rot=R,
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights,
            spec=0.22, emissive=em_boost * 0.45,
            surface_fn=_make_claude_face_shader(ex_k),
        )

    if ghost_lines:
        p0s = np.array([g[0] for g in ghost_lines], F32)
        p1s = np.array([g[1] for g in ghost_lines], F32)
        draw_line_3d(fb, cam, p0s, p1s, CLAUDE["wood_tip"], width_px=1.1, mat_id=MAT_GLOW, additive=True, alpha=0.42)


from ._characters_llms import (
    CHONK,
    DIPSY,
    INKY,
    KIMI,
    MINI,
    draw_chonk_3d,
    draw_dipsy_3d,
    draw_inky_3d,
    draw_kimi_3d,
    draw_mini_3d,
)

__all__ = [
    "GEMMA",
    "NEON",
    "CLAUDE",
    "MINI",
    "INKY",
    "CHONK",
    "KIMI",
    "DIPSY",
    "draw_gemma_3d",
    "draw_neon_3d",
    "draw_claude_3d",
    "draw_mini_3d",
    "draw_inky_3d",
    "draw_chonk_3d",
    "draw_kimi_3d",
    "draw_dipsy_3d",
]
