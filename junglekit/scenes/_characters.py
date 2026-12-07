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

import math

import numpy as np

from ._gfx3d import (
    F32,
    I32,
    MAT_CHAR,
    MAT_GLOW,
    Camera3D,
    FrameBuffer3D,
    draw_capsule_3d,
    draw_ellipsoid_3d,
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


# -----------------------------------------------------------------------------
# Local 3D character frame helper
# -----------------------------------------------------------------------------
def _rot_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Build 3x3 orthonormal rotation matrix (columns: local +X viewer-right, +Y up, +Z face-fwd)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], F32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], F32)
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], F32)
    return (Ry @ Rx @ Rz).astype(F32)


def _xform(pos: np.ndarray, R: np.ndarray, scale: float, lx: float, ly: float, lz: float) -> np.ndarray:
    return pos + F32(scale) * (R @ np.array([lx, ly, lz], F32))


def _resolve_arm_pose(spec, side: int, outfit: str, t: float, sh_y: float = 1.15, sh_x: float = 0.19):
    """Resolve arm specification into `(shoulder, elbow, hand, is_point)` in local coordinates.

    `side = -1` for viewer-left (character's right), `+1` for viewer-right (character's left).
    Presets: "point", "clap", "conduct", "roast", "up", "wave", "decks",
             "steer", "balance", "warm", "cheer", "hype", "hip", "fist", "rest",
             or numeric tuple `(pitch, spread[, elbow_bend])` in radians.
    """
    sh = np.array([side * sh_x, sh_y, 0.0], F32)
    is_point = False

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

    if isinstance(spec, str):
        s = spec.lower()
        if s == "point":
            # Iconic smug pointing pose (reference sheet #2: arm swept high & outward!)
            wag = 0.045 * math.sin(t * 7.5)
            elb = sh + np.array([side * 0.21, 0.15 + wag * 0.4, 0.10], F32)
            hnd = elb + np.array([side * 0.19, 0.21 + wag, 0.10], F32)
            return sh, elb, hnd, True
        if s == "fist":
            # Cheeky clenched fist raised near shoulder (ref #2 right arm!)
            bob = 0.025 * math.sin(t * 5.0)
            elb = sh + np.array([side * 0.13, -0.17, 0.06], F32)
            hnd = elb + np.array([-side * 0.02, 0.16 + bob, 0.13], F32)
            return sh, elb, hnd, False
        if s == "clap":
            # Rhythmic beat clapping right in front of chest!
            gap = 0.02 + 0.10 * (0.5 + 0.5 * math.sin(t * 14.0))
            elb = sh + np.array([side * 0.09, -0.14, 0.16], F32)
            hnd = np.array([side * gap, sh_y - 0.08, 0.30], F32)
            return sh, elb, hnd, False
        if s == "conduct":
            # Crisp tempo-conducting sweep
            sw_x = 0.12 * math.sin(t * 8.0 + side * 0.6)
            sw_y = 0.14 * math.cos(t * 8.0)
            elb = sh + np.array([side * 0.14, 0.02 + sw_y * 0.4, 0.16], F32)
            hnd = elb + np.array([side * 0.08 + sw_x, 0.16 + sw_y, 0.16], F32)
            return sh, elb, hnd, True
        if s == "roast":
            # Holding marshmallow stick gently out toward fire
            sw = 0.025 * math.sin(t * 2.8)
            elb = sh + np.array([side * 0.04, -0.15, 0.18], F32)
            hnd = elb + np.array([-side * 0.06, 0.03 + sw, 0.24], F32)
            return sh, elb, hnd, False
        if s == "guitar_l":
            # Fretting hand extended out along guitar/bass/keytar neck
            fr = 0.04 * math.sin(t * 6.5)
            elb = sh + np.array([side * 0.14, -0.16, 0.15], F32)
            hnd = elb + np.array([side * (0.16 + fr), 0.02 + 0.03 * math.cos(t * 6.5), 0.16], F32)
            return sh, elb, hnd, False
        if s == "guitar_r":
            # Strumming / picking hand pumping rhythmically over body
            st = 0.065 * math.sin(t * 14.0)
            elb = sh + np.array([side * 0.10, -0.16, 0.14], F32)
            hnd = elb + np.array([-side * 0.15, -0.05 + st, 0.16], F32)
            return sh, elb, hnd, False
        if s == "piano":
            # Hands gracefully playing piano / synth keys
            tap = 0.035 * math.sin(t * 11.0 + side * 1.7)
            drift = 0.04 * math.sin(t * 3.2 + side)
            elb = sh + np.array([side * 0.08, -0.17, 0.16], F32)
            hnd = elb + np.array([drift, -0.03 + tap, 0.22], F32)
            return sh, elb, hnd, False
        if s == "violin_l":
            # Raised left hand holding violin neck near cheek/shoulder
            vib = 0.018 * math.sin(t * 16.0)
            elb = sh + np.array([side * 0.06, -0.08, 0.22], F32)
            hnd = elb + np.array([-side * 0.02 + vib, 0.16, 0.18], F32)
            return sh, elb, hnd, False
        if s == "violin_r":
            # Graceful bowing arm sweeping across violin strings
            bow = 0.15 * math.sin(t * 5.2)
            elb = sh + np.array([side * (0.16 + bow * 0.5), -0.04, 0.16], F32)
            hnd = elb + np.array([-side * (0.10 - bow * 0.6), 0.06 + 0.04 * math.cos(t * 5.2), 0.16], F32)
            return sh, elb, hnd, False
        if s == "drum_up":
            elb = sh + np.array([side * 0.14, 0.04, 0.16], F32)
            hnd = elb + np.array([-side * 0.02, 0.22, 0.15], F32)
            return sh, elb, hnd, False
        if s == "drum_hit":
            elb = sh + np.array([side * 0.12, -0.11, 0.19], F32)
            hnd = elb + np.array([-side * 0.05, -0.09, 0.22], F32)
            return sh, elb, hnd, False
        if s == "tea":
            # Cozy teacup sip raised gently near chin/chest
            sip = 0.04 * math.sin(t * 2.2)
            elb = sh + np.array([side * 0.07, -0.15, 0.15], F32)
            hnd = elb + np.array([-side * 0.11, 0.12 + sip, 0.14], F32)
            return sh, elb, hnd, False
        if s == "craft":
            # Both hands tinkering delicately at a craft table in front
            wk = 0.04 * math.sin(t * 9.0 + side * 1.6)
            elb = sh + np.array([side * 0.06, -0.16, 0.16], F32)
            hnd = elb + np.array([-side * 0.10 + wk * 0.5, -0.03 + wk, 0.20], F32)
            return sh, elb, hnd, False
        if s == "swim":
            # Alternating water-paddling stroke!
            ph = t * 5.0 + (0.0 if side < 0 else math.pi)
            sw_z = 0.20 + 0.14 * math.sin(ph)
            sw_y = -0.04 + 0.12 * math.cos(ph)
            elb = sh + np.array([side * 0.16, sw_y * 0.5, sw_z * 0.55], F32)
            hnd = elb + np.array([side * 0.10, sw_y, sw_z * 0.65], F32)
            return sh, elb, hnd, False
        if s == "dance":
            # Energetic beat-synced dance arm sway & bounce!
            ph = t * 6.8 + (0.0 if side < 0 else math.pi * 0.85)
            elb = sh + np.array([side * (0.18 + 0.06 * math.sin(ph)), 0.04 + 0.12 * math.cos(ph), 0.10], F32)
            hnd = elb + np.array([side * (0.08 + 0.08 * math.cos(ph)), 0.18 + 0.10 * math.sin(ph), 0.12], F32)
            return sh, elb, hnd, False
        if s == "toast":
            # Festive mug/goblet raised forward & slightly inward in a cheerful clink bob!
            bob = 0.045 * math.sin(t * 5.6 + side * 0.6)
            elb = sh + np.array([side * 0.10, -0.05 + bob * 0.4, 0.18], F32)
            hnd = elb + np.array([-side * 0.06, 0.17 + bob, 0.16], F32)
            return sh, elb, hnd, False
        if s == "hold_gift":
            # Cradling a wrapped present warmly in front of torso with excited bounce!
            bob = 0.028 * math.sin(t * 6.2)
            elb = sh + np.array([side * 0.09, -0.15 + bob * 0.5, 0.14], F32)
            hnd = np.array([side * 0.13, sh_y - 0.14 + bob, 0.30], F32)
            return sh, elb, hnd, False
        if s == "reach_up":
            # Stretching high upward & forward to hang an ornament/tinsel on a high branch!
            sw = 0.035 * math.sin(t * 3.8 + side)
            elb = sh + np.array([side * 0.11, 0.18, 0.13], F32)
            hnd = elb + np.array([-side * 0.02 + sw, 0.23, 0.14], F32)
            return sh, elb, hnd, False
        if s == "clasp":
            # Hands brought gently together in front of heart/chest in peaceful reverence!
            breathe = 0.014 * math.sin(t * 2.2)
            elb = sh + np.array([side * 0.08, -0.16, 0.12], F32)
            hnd = np.array([side * 0.03, sh_y - 0.14 + breathe, 0.24], F32)
            return sh, elb, hnd, False
        if s == "bat_paw":
            # Playful cat-like paw batting swipe at a shiny dangling ornament!
            ph = t * 7.8 + (0.0 if side < 0 else math.pi)
            sw_x = 0.11 * math.sin(ph)
            sw_y = -0.07 * abs(math.sin(ph))
            elb = sh + np.array([side * 0.13, -0.04 + sw_y * 0.5, 0.17], F32)
            hnd = elb + np.array([side * 0.04 + sw_x, 0.08 + sw_y, 0.18], F32)
            return sh, elb, hnd, False
        if s in ("up", "cheer", "hype"):
            bob = 0.07 * math.sin(t * 6.5 + side)
            elb = sh + np.array([side * 0.15, 0.13 + bob * 0.5, 0.11], F32)
            hnd = elb + np.array([side * 0.08, 0.23 + bob, 0.08], F32)
            return sh, elb, hnd, False
        if s == "wave":
            sw = 0.10 * math.sin(t * 7.5 + side)
            elb = sh + np.array([side * 0.17, 0.10, 0.12], F32)
            hnd = elb + np.array([side * (0.06 + sw), 0.22, 0.09], F32)
            return sh, elb, hnd, False
        if s == "decks":
            mv = 0.04 * math.sin(t * 8.0 + side * 1.4)
            elb = sh + np.array([side * 0.08, -0.15, 0.17], F32)
            hnd = elb + np.array([-side * 0.04 + mv, -0.05, 0.21], F32)
            return sh, elb, hnd, False
        if s == "steer":
            elb = sh + np.array([side * 0.06, -0.09, 0.19], F32)
            hnd = elb + np.array([-side * 0.05, 0.02, 0.21], F32)
            return sh, elb, hnd, False
        if s == "balance":
            sw = 0.06 * math.sin(t * 4.0 + side * 1.5)
            elb = sh + np.array([side * 0.24, -0.04 + sw, 0.05], F32)
            hnd = elb + np.array([side * 0.22, 0.03 + sw, 0.07], F32)
            return sh, elb, hnd, False
        if s == "warm":
            w = 0.02 * math.sin(t * 3.0 + side)
            elb = sh + np.array([side * 0.05, -0.15, 0.17], F32)
            hnd = elb + np.array([-side * 0.08, 0.02 + w, 0.19], F32)
            return sh, elb, hnd, False
        if s == "hip":
            elb = sh + np.array([side * 0.18, -0.14, 0.02], F32)
            hnd = np.array([side * 0.16, sh_y - 0.24, 0.08], F32)
            return sh, elb, hnd, False
        # Default "rest"
        sw = 0.025 * math.sin(t * 2.4 + side)
        elb = sh + np.array([side * 0.07, -0.20, 0.03 + sw], F32)
        hnd = elb + np.array([side * 0.03, -0.19, 0.05 + sw], F32)
        return sh, elb, hnd, False

    # Numeric tuple (pitch, spread[, elbow_bend])
    pitch = float(spec[0]) if len(spec) >= 1 else 0.0
    spread = float(spec[1]) if len(spec) >= 2 else 0.25
    bend = float(spec[2]) if len(spec) >= 3 else 0.35
    u_dir = np.array(
        [
            side * math.sin(spread),
            -math.cos(pitch) * math.cos(spread),
            math.sin(pitch) * math.cos(spread),
        ],
        F32,
    )
    elb = sh + u_dir * F32(0.22)
    p2 = pitch + bend
    s2 = max(0.0, spread - 0.14)
    f_dir = np.array(
        [
            side * math.sin(s2),
            -math.cos(p2) * math.cos(s2),
            math.sin(p2) * math.cos(s2),
        ],
        F32,
    )
    hnd = elb + f_dir * F32(0.21)
    return sh, elb, hnd, False


# -----------------------------------------------------------------------------
# 3D Anime Head & Outfit Surface Shaders
# -----------------------------------------------------------------------------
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

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)

        # Porcelain skin with gentle chin shading
        chin = np.clip((-ly - F32(0.38)) * F32(1.5), F32(0.0), F32(0.45))
        out[:] = skin * (F32(1.0) - chin[:, None]) + skin_sh * chin[:, None]

        # Straight wispy bangs sitting right above her eyes + soft center notch + cheek locks
        bangs_y = (
            F32(0.14)
            + F32(0.055) * np.exp(-np.square(lx * F32(7.0)))   # tiny cute center split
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

        if is_hair.any():
            strands = F32(0.5) + F32(0.5) * np.sin(np.arctan2(lx, lz) * F32(18.0))
            ring = np.exp(-np.square((ly - F32(0.40)) * F32(4.6))) * (F32(0.65) + F32(0.35) * strands)
            low_sh = np.clip((-ly - F32(0.04)) * F32(1.4), F32(0.0), F32(0.65))
            tip_tint = np.clip((F32(0.24) - ly) * F32(2.6), F32(0.0), F32(0.48)) * (lz > F32(0.25))
            mix_sh = np.maximum(low_sh, tip_tint)
            hc = hair * (F32(1.0) - mix_sh[:, None]) + hair_sh * mix_sh[:, None]
            hc = hc * (F32(1.0) - ring[:, None] * F32(0.65)) + hair_hi * (ring[:, None] * F32(0.65))
            out[is_hair] = hc[is_hair]

        face = (~is_hair) & (lz > F32(0.28))
        if not face.any():
            return out, em

        # Rosy cheek blush directly under outer eyes (matches reference sheets!)
        b_l = ((lx + F32(0.42)) / F32(0.17)) ** 2 + ((ly + F32(0.23)) / F32(0.10)) ** 2
        b_r = ((lx - F32(0.42)) / F32(0.17)) ** 2 + ((ly + F32(0.23)) / F32(0.10)) ** 2
        b_d2 = np.minimum(b_l, b_r)
        blush_str = F32(0.75) if ex_key in ("happy", "hype", "wink", "tease") else F32(0.58)
        bw = np.exp(-b_d2 * F32(1.45)) * blush_str * face
        out = out * (F32(1.0) - bw[:, None]) + blush * bw[:, None]

        # Eyes: wide expressive smug/half-lidded sky-blue eyes!
        is_smug_lids = ex_key in ("idle", "smug", "tease", "focused", "determined")
        for side_x in (-0.31, 0.31):
            ex = lx - F32(side_x)
            ey = ly + F32(0.06)

            if ex_key == "blink":
                arc = face & (np.abs(ex) < F32(0.17)) & (np.abs(ey - (F32(-0.04) + F32(1.7) * ex * ex)) < F32(0.036))
                out[arc] = eye_dark
                continue
            if ex_key in ("happy", "hype") or (ex_key == "wink" and side_x > 0.0):
                arc = face & (np.abs(ex) < F32(0.17)) & (np.abs(ey - (F32(0.05) - F32(2.2) * ex * ex)) < F32(0.040))
                out[arc] = eye_dark
                continue

            # Wide almond sclera + sky-blue iris
            ew = F32(0.185)
            eh = F32(0.135) if is_smug_lids else F32(0.165)
            lid_y = F32(0.055) if is_smug_lids else F32(0.105)
            if ex_key in ("focused", "determined"):
                lid_y = F32(0.055) + F32(0.14) * (F32(-side_x) * ex / F32(0.31))

            r2_e = (ex / ew) ** 2 + (ey / eh) ** 2
            in_eye = face & (r2_e < F32(1.08)) & (ey < lid_y)
            if in_eye.any():
                out[in_eye] = white
                # Circular sky-blue iris centered nicely inside the almond sclera
                ir2 = (ex / F32(0.115)) ** 2 + ((ey + F32(0.01)) / F32(0.125)) ** 2
                iris = in_eye & (ir2 < F32(1.0))
                if iris.any():
                    # Deep cobalt top -> bright glowing sky-cyan lower crescent!
                    gt = np.clip((ey[iris] + F32(0.12)) / F32(0.22), F32(0.0), F32(1.0))[:, None]
                    ic = eye_hi * (F32(1.0) - gt * F32(0.75)) + eye_lo * (gt * F32(0.75))
                    pupil = iris & (((ex / F32(0.055)) ** 2 + ((ey + F32(0.005)) / F32(0.060)) ** 2) < F32(1.0))
                    out[iris] = ic
                    out[pupil] = eye_dark
                    em[iris] = eye_hi * F32(0.22)

                # Crisp white specular catchlight (extra starlight sparkle in "awe"!)
                spark = in_eye & (((ex + F32(0.045)) ** 2 + (ey - F32(0.022)) ** 2) < F32(0.042 ** 2))
                if ex_key == "awe":
                    spark2 = in_eye & (((ex - F32(0.045)) ** 2 + (ey + F32(0.035)) ** 2) < F32(0.030 ** 2))
                    spark = spark | spark2
                out[spark] = white
                em[spark] = white * F32(0.45 if ex_key == "awe" else 0.35)

            # Iconic thick dark half-lidded upper eyelash line!
            lash = (
                face
                & (np.abs(ex) < F32(0.205))
                & (ey >= lid_y - F32(0.025))
                & (ey <= lid_y + F32(0.048))
            )
            out[lash] = eye_dark

        # Mouth at (0, -0.35)
        mx = lx
        my = ly + F32(0.35)
        if ex_key in ("talk", "happy", "hype", "sing", "tease"):
            # Cheerful open cheeky smile (ref #2!)
            mr2 = (mx / F32(0.125)) ** 2 + (my / F32(0.088)) ** 2
            in_m = face & (mr2 < F32(1.0))
            if in_m.any():
                out[in_m] = mouth_col
                deep = in_m & (my > F32(0.01))
                out[deep] = mouth_deep
        elif ex_key == "awe":
            # Gentle peaceful little 'o' / serene warm wonder smile
            ar2 = (mx / F32(0.068)) ** 2 + (my / F32(0.058)) ** 2
            in_a = face & (ar2 < F32(1.0))
            if in_a.any():
                out[in_a] = mouth_col
        elif ex_key in ("smug", "idle", "wink", "blink"):
            # Confident cheeky curved smug grin (unmistakable at every distance!)
            s_curve = F32(0.042) * (mx / F32(0.145)) ** 2 - F32(0.018)
            m_line = face & (np.abs(mx) < F32(0.155)) & (np.abs(my - s_curve) < F32(0.028))
            out[m_line] = mouth_smug
            # Subtle rosy lip smile shadow right under grin center
            lip = face & (np.abs(mx) < F32(0.10)) & (my < s_curve - F32(0.015)) & (my > s_curve - F32(0.055))
            out[lip] = out[lip] * F32(0.55) + mouth_col * F32(0.45)
        else:
            s_curve = F32(0.025) * (mx / F32(0.11)) ** 2
            m_line = face & (np.abs(mx) < F32(0.115)) & (np.abs(my - s_curve) < F32(0.024))
            out[m_line] = mouth_smug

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

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.broadcast_to(w.reshape(1, 3), (n, 3)).copy()
        em = np.full((n, 3), F32(0.18), F32) * w

        # Subtle grey rim bevel around outer edge
        rr = np.hypot(lx, ly)
        bevel = (rr > F32(0.84)) | (lz < F32(0.15))
        out[bevel] = rim_sh

        # Crisp 4-color G ring on front face
        front = lz > F32(0.18)
        ring = front & (rr >= F32(0.36)) & (rr <= F32(0.76))
        if ring.any():
            ang = np.arctan2(ly, lx)  # -pi..pi; 0 is +X (right)
            # Open gap on right-upper quadrant (0.12 .. 0.65 rad) for the 'G' opening
            gap = (ang > F32(0.10)) & (ang < F32(0.72))
            ring_g = ring & (~gap)
            # Top red, left yellow, bottom green, right-lower blue
            is_r = ring_g & (ang >= F32(0.72)) & (ang < F32(2.35))
            is_y = ring_g & ((ang >= F32(2.35)) | (ang < F32(-2.35)))
            is_g = ring_g & (ang >= F32(-2.35)) & (ang < F32(-0.78))
            is_b = ring_g & (ang >= F32(-0.78)) & (ang <= F32(0.10))
            out[is_r] = r_c
            out[is_y] = y_c
            out[is_g] = g_c
            out[is_b] = b_c
            em[is_r] = r_c * F32(0.32)
            em[is_y] = y_c * F32(0.32)
            em[is_g] = g_c * F32(0.32)
            em[is_b] = b_c * F32(0.32)

        # Blue horizontal G crossbar on right
        bar = front & (lx >= F32(0.02)) & (lx <= F32(0.76)) & (np.abs(ly + F32(0.02)) < F32(0.16))
        if bar.any():
            out[bar] = b_c
            em[bar] = b_c * F32(0.32)

        return out, em

    return surface_fn


# Precomputed 14-pleat A-line skirt mesh template (3 rings: waist -> upper stripe -> hem)
def _build_skirt_template(n_seg: int = 14):
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=F32)
    # Subtle pleated zigzag radius modulation
    pleat_r = (1.0 + 0.055 * ((np.arange(n_seg) % 2) * 2.0 - 1.0)).astype(F32)
    ca = np.cos(ang) * pleat_r
    sa = np.sin(ang) * pleat_r
    # 4 rings (y_frac, rad_frac): 0=waist, 1=stripe_top, 2=stripe_bot, 3=hem_bot
    rings = ((1.0, 0.0), (0.20, 0.80), (0.09, 0.91), (0.0, 1.0))
    tris = []
    band_id = []
    pleat_parity = []
    for r in range(3):
        b0 = r * n_seg
        b1 = (r + 1) * n_seg
        for i in range(n_seg):
            j = (i + 1) % n_seg
            # Outward CCW winding
            tris.append((b0 + i, b1 + i, b1 + j))
            tris.append((b0 + i, b1 + j, b0 + j))
            band_id.extend((r, r))
            pleat_parity.extend((i % 2, i % 2))
    return (
        ca,
        sa,
        rings,
        np.array(tris, I32),
        np.array(band_id, I32),
        np.array(pleat_parity, I32),
    )


_SKIRT_CA, _SKIRT_SA, _SKIRT_RINGS, _SKIRT_TRIS, _SKIRT_BAND, _SKIRT_PARITY = _build_skirt_template(14)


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
    n_seg = len(_SKIRT_CA)
    verts_l = np.empty((4 * n_seg, 3), F32)
    for idx_r, (yf, rf) in enumerate(_SKIRT_RINGS):
        yy = F32(y_bot + (y_top - y_bot) * yf)
        rr = F32(r_top + (r_bot - r_top) * rf)
        s = slice(idx_r * n_seg, (idx_r + 1) * n_seg)
        verts_l[s, 0] = _SKIRT_CA * rr
        verts_l[s, 1] = yy
        verts_l[s, 2] = _SKIRT_SA * (rr * F32(0.92))
    verts_w = pos[None, :] + (verts_l * F32(sc)) @ R.T
    cols = np.where(
        (_SKIRT_BAND == 1)[:, None],
        stripe_col[None, :],
        np.where((_SKIRT_PARITY == 0)[:, None], base_col[None, :], dark_col[None, :]),
    ).astype(F32)
    rasterize_triangles(
        fb, cam, verts_w, _SKIRT_TRIS, cols, mat_ids=MAT_CHAR,
        light_dir=ldir, amb_sky=(0.30, 0.34, 0.44), amb_gnd=(0.14, 0.12, 0.18),
        point_lights=point_lights, cull_back=False, spec_strength=0.10,
    )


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

    ex_key = (expr or "idle").strip().lower()

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)

        chin = np.clip((-ly - F32(0.38)) * F32(1.5), F32(0.0), F32(0.45))
        out[:] = skin * (F32(1.0) - chin[:, None]) + skin_sh * chin[:, None]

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
            strands = F32(0.5) + F32(0.5) * np.sin(np.arctan2(lx, lz) * F32(18.0))
            ring = np.exp(-np.square((ly - F32(0.40)) * F32(4.6))) * (F32(0.65) + F32(0.35) * strands)
            low_sh = np.clip((-ly - F32(0.04)) * F32(1.4), F32(0.0), F32(0.72))
            hc = hair * (F32(1.0) - low_sh[:, None]) + hair_sh * low_sh[:, None]
            hc = hc * (F32(1.0) - ring[:, None] * F32(0.62)) + hair_hi * (ring[:, None] * F32(0.62))

            c_str = is_hair & (lx < F32(-0.55)) & (ly < F32(0.22)) & (lz > F32(-0.25))
            p_str = is_hair & (lx > F32(0.55)) & (ly < F32(0.22)) & (lz > F32(-0.25))
            if c_str.any():
                hc[c_str] = cyan
                em[c_str] = cyan * F32(0.38)
            if p_str.any():
                hc[p_str] = pink
                em[p_str] = pink * F32(0.38)
            out[is_hair] = hc[is_hair]

        face = (~is_hair) & (lz > F32(0.28))
        if not face.any():
            return out, em

        b_l = ((lx + F32(0.42)) / F32(0.16)) ** 2 + ((ly + F32(0.23)) / F32(0.10)) ** 2
        b_r = ((lx - F32(0.42)) / F32(0.16)) ** 2 + ((ly + F32(0.23)) / F32(0.10)) ** 2
        bw = np.exp(-np.minimum(b_l, b_r) * F32(1.45)) * F32(0.52) * face
        out = out * (F32(1.0) - bw[:, None]) + blush * bw[:, None]

        # Cool half-lidded luminous cyan-blue eyes!
        is_cool_lids = ex_key in ("idle", "smug", "tease", "focused", "determined")
        for side_x in (-0.30, 0.30):
            ex = lx - F32(side_x)
            ey = ly + F32(0.05)

            if ex_key == "blink":
                arc = face & (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(-0.04) + F32(1.7) * ex * ex)) < F32(0.036))
                out[arc] = eye_dark
                continue
            if ex_key in ("happy", "hype") or (ex_key == "wink" and side_x > 0.0):
                arc = face & (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(0.05) - F32(2.2) * ex * ex)) < F32(0.040))
                out[arc] = eye_dark
                continue

            ew = F32(0.175)
            eh = F32(0.135) if is_cool_lids else F32(0.16)
            lid_y = F32(0.055) if is_cool_lids else F32(0.10)
            r2_e = (ex / ew) ** 2 + (ey / eh) ** 2
            in_eye = face & (r2_e < F32(1.08)) & (ey < lid_y)
            if in_eye.any():
                out[in_eye] = white
                ir2 = (ex / F32(0.115)) ** 2 + ((ey + F32(0.01)) / F32(0.125)) ** 2
                iris = in_eye & (ir2 < F32(1.0))
                if iris.any():
                    gt = np.clip((ey[iris] + F32(0.12)) / F32(0.22), F32(0.0), F32(1.0))[:, None]
                    ic = eye_hi * (F32(1.0) - gt * F32(0.70)) + eye_lo * (gt * F32(0.70))
                    pupil = iris & (((ex / F32(0.05)) ** 2 + ((ey + F32(0.005)) / F32(0.055)) ** 2) < F32(1.0))
                    out[iris] = ic
                    out[pupil] = eye_dark
                    em[iris] = eye_hi * F32(0.32)

                spark = in_eye & (((ex + F32(0.045)) ** 2 + (ey - F32(0.02)) ** 2) < F32(0.042 ** 2))
                if ex_key == "awe":
                    spark2 = in_eye & (((ex - F32(0.045)) ** 2 + (ey + F32(0.035)) ** 2) < F32(0.030 ** 2))
                    spark = spark | spark2
                out[spark] = white
                em[spark] = white * F32(0.45 if ex_key == "awe" else 0.36)

            lash = face & (np.abs(ex) < F32(0.195)) & (ey >= lid_y - F32(0.025)) & (ey <= lid_y + F32(0.046))
            out[lash] = eye_dark

        mx = lx
        my = ly + F32(0.35)
        if ex_key in ("talk", "happy", "hype", "sing"):
            mr2 = (mx / F32(0.115)) ** 2 + (my / F32(0.082)) ** 2
            in_m = face & (mr2 < F32(1.0))
            if in_m.any():
                out[in_m] = mouth_col
                out[in_m & (my > F32(0.005))] = mouth_deep
        elif ex_key == "awe":
            ar2 = (mx / F32(0.068)) ** 2 + (my / F32(0.058)) ** 2
            in_a = face & (ar2 < F32(1.0))
            if in_a.any():
                out[in_a] = mouth_col
        else:
            s_curve = F32(0.026) * (mx / F32(0.11)) ** 2 - F32(0.01)
            m_line = face & (np.abs(mx) < F32(0.115)) & (np.abs(my - s_curve) < F32(0.024))
            out[m_line] = mouth_col

        return out, em

    return surface_fn


# -----------------------------------------------------------------------------
# Shared humanoid accessories (headphones, goggles, glowstick, scarf, randoseru)
# -----------------------------------------------------------------------------
def _draw_headphones(fb, cam, pos, R, scale, head_y, body_col, led_col, light_dir, point_lights):
    pts = [
        _xform(pos, R, scale, -0.27, head_y + 0.02, 0.01),
        _xform(pos, R, scale, -0.23, head_y + 0.22, 0.01),
        _xform(pos, R, scale, 0.00, head_y + 0.30, 0.01),
        _xform(pos, R, scale, 0.23, head_y + 0.22, 0.01),
        _xform(pos, R, scale, 0.27, head_y + 0.02, 0.01),
    ]
    for a, b in zip(pts[:-1], pts[1:]):
        draw_capsule_3d(
            fb, cam, a, b, 0.026 * scale, body_col,
            mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.35,
        )
    for sx in (-0.27, 0.27):
        c_cup = _xform(pos, R, scale, sx, head_y - 0.02, 0.01)
        draw_ellipsoid_3d(
            fb, cam, c_cup, (0.062 * scale, 0.095 * scale, 0.090 * scale), body_col, rot=R,
            mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.4,
        )
        c_led = _xform(pos, R, scale, sx + (0.044 if sx > 0 else -0.044), head_y - 0.02, 0.01)
        draw_ellipsoid_3d(
            fb, cam, c_led, (0.024 * scale, 0.060 * scale, 0.060 * scale), led_col, rot=R,
            mat_id=MAT_GLOW, light_dir=light_dir, point_lights=point_lights, emissive=0.75,
        )


def _draw_goggles(fb, cam, pos, R, scale, head_y, frame_col, lens_col, light_dir, point_lights, on_forehead=True):
    gy = head_y + (0.14 if on_forehead else -0.01)
    gz = 0.21 if on_forehead else 0.24
    for sx in (-1.0, 1.0):
        draw_capsule_3d(
            fb, cam,
            _xform(pos, R, scale, sx * 0.25, gy, 0.02),
            _xform(pos, R, scale, sx * 0.17, gy, gz),
            0.022 * scale, frame_col,
            mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights,
        )
        lc = _xform(pos, R, scale, sx * 0.098, gy, gz + 0.015)
        draw_ellipsoid_3d(
            fb, cam, lc, (0.092 * scale, 0.062 * scale, 0.045 * scale), frame_col, rot=R,
            mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.45,
        )
        gl = _xform(pos, R, scale, sx * 0.098, gy, gz + 0.036)
        draw_ellipsoid_3d(
            fb, cam, gl, (0.075 * scale, 0.048 * scale, 0.032 * scale), lens_col, rot=R,
            mat_id=MAT_GLOW, light_dir=light_dir, point_lights=point_lights, spec=0.85, emissive=0.45,
        )


def _draw_scarf(fb, cam, pos, R, scale, neck_y, col, col2, sway, t, light_dir, point_lights):
    ring = _xform(pos, R, scale, 0.0, neck_y, 0.01)
    draw_ellipsoid_3d(
        fb, cam, ring, (0.165 * scale, 0.060 * scale, 0.155 * scale), col, rot=R,
        mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.06,
    )
    s1 = _xform(pos, R, scale, 0.12, neck_y - 0.02, -0.12)
    s2 = _xform(pos, R, scale, 0.20 + sway * 0.20, neck_y - 0.10 + 0.03 * math.sin(t * 7.0), -0.32)
    s3 = _xform(pos, R, scale, 0.25 + sway * 0.38, neck_y - 0.16 + 0.05 * math.sin(t * 7.0 - 1.0), -0.50)
    draw_capsule_3d(fb, cam, s1, s2, 0.048 * scale, col, r1=0.042 * scale, color_b=col2,
                    mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.06)
    draw_capsule_3d(fb, cam, s2, s3, 0.042 * scale, col2, r1=0.030 * scale, color_b=col,
                    mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.06)


def _draw_randoseru(fb, cam, pos, R, scale, y_off, light_dir, point_lights):
    """Glossy maroon Japanese randoseru school backpack (official turnaround ref #1)."""
    bag_c = _xform(pos, R, scale, 0.0, 1.01 + y_off, -0.22)
    draw_ellipsoid_3d(
        fb, cam, bag_c, (0.195 * scale, 0.195 * scale, 0.115 * scale), GEMMA["bag"], rot=R,
        mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights,
        spec=0.55, spec_power=36.0, rim_color=GEMMA["bag_hi"], rim_strength=0.22,
    )
    # Shoulder straps curving over shoulders
    for sx in (-0.15, 0.15):
        p_back = _xform(pos, R, scale, sx, 1.15 + y_off, -0.16)
        p_sh = _xform(pos, R, scale, sx, 1.20 + y_off, 0.03)
        p_front = _xform(pos, R, scale, sx * 1.05, 0.94 + y_off, 0.11)
        draw_capsule_3d(fb, cam, p_back, p_sh, 0.028 * scale, GEMMA["bag_dark"], color_b=GEMMA["bag"],
                        mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.35)
        draw_capsule_3d(fb, cam, p_sh, p_front, 0.026 * scale, GEMMA["bag"], color_b=GEMMA["bag_dark"],
                        mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.35)
    # Silver stud rivets on lower back flap
    for sx in (-0.09, 0.09):
        draw_ellipsoid_3d(
            fb, cam, _xform(pos, R, scale, sx, 0.87 + y_off, -0.32), 0.020 * scale, GEMMA["collar_sh"],
            mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.85,
        )


def _draw_glowstick(fb, cam, hand_w, R, scale, glowstick):
    col = GEMMA["accent"] if glowstick is True else v3(glowstick)
    tip = hand_w + F32(scale) * (R @ np.array([0.07, 0.32, 0.11], F32))
    draw_line_3d(fb, cam, hand_w, tip, col, width_px=max(1.5, 2.2 * scale), mat_id=MAT_GLOW, additive=True, glow=0.8)
    draw_line_3d(fb, cam, hand_w, tip, v3(1.0, 1.0, 1.0), width_px=max(0.9, 1.1 * scale), mat_id=MAT_GLOW, additive=True)
    sx, sy, dz, ok = cam.project(tip)
    if bool(ok):
        fb.get_stamper().soft_splat(fb, sx, sy, dz, cam.pixel_radius(0.15 * scale, dz), col * F32(0.85), additive=True)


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

    _, _, z_mid, ok = cam.project(_xform(p, R, sc, 0.0, 1.05 + y_off, 0.0))
    if not bool(ok) or float(z_mid) > 125.0:
        return

    ldir = normalize3(light_dir)
    pls = tuple((v3(pl[0]), v3(pl[1]), max(float(pl[2]) if len(pl) >= 3 else 12.0, 1e-3)) if not isinstance(pl, dict)
                else (v3(pl["pos"]), v3(pl["color"]), max(float(pl.get("radius", 12.0)), 1e-3)) for pl in point_lights) if point_lights else ()
    point_lights = pls
    head_y = 1.43 + y_off + float(head_bob)
    neck_y = 1.22 + y_off + float(head_bob) * 0.4
    fast = int(lod) <= 0

    # Outfit tuning while keeping iconic sailor blouse + navy bow + pleated skirt unmistakable
    blouse_col = GEMMA["white"]
    blouse_sh = GEMMA["collar_sh"]
    skirt_col = GEMMA["beret"]
    skirt_dark = GEMMA["navy_dark"]
    stripe_col = GEMMA["white"]
    if out_k in ("snow", "winter"):
        blouse_col = GEMMA["tights"]
        stripe_col = GEMMA["accent"]

    # --- 1. Slender White-Tights Legs & Black Mary Jane Shoes ---
    if not is_seated:
        stance_w = 0.135 if out_k in ("snow", "winter") else 0.095
        knee_z = 0.07 if out_k in ("snow", "winter") else 0.015
        for sx in (-1.0, 1.0):
            hip = _xform(p, R, sc, sx * stance_w, 0.68 + y_off, 0.0)
            ankle = _xform(p, R, sc, sx * (stance_w + 0.01), 0.08 + y_off, 0.01)
            if fast:
                draw_capsule_3d(fb, cam, hip, ankle, 0.058 * sc, GEMMA["tights"], r1=0.044 * sc, color_b=GEMMA["shoe"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.08)
            else:
                knee = _xform(p, R, sc, sx * (stance_w + 0.01), 0.36 + y_off, knee_z)
                draw_capsule_3d(fb, cam, hip, knee, 0.062 * sc, GEMMA["tights"], r1=0.052 * sc, color_b=GEMMA["tights_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.08)
                draw_capsule_3d(fb, cam, knee, ankle, 0.050 * sc, GEMMA["tights"], r1=0.042 * sc, color_b=GEMMA["tights_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.08)
                shoe_c = _xform(p, R, sc, sx * (stance_w + 0.01), 0.048 + y_off, 0.065)
                draw_ellipsoid_3d(fb, cam, shoe_c, (0.056 * sc, 0.045 * sc, 0.095 * sc), GEMMA["shoe"], rot=R,
                                  mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.45, spec_power=32.0)
                if out_k in ("snow", "winter"):
                    draw_capsule_3d(fb, cam, _xform(p, R, sc, sx * (stance_w + 0.01), 0.20 + y_off, 0.01), ankle,
                                    0.056 * sc, GEMMA["beret"], r1=0.060 * sc,
                                    mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
    else:
        for sx in (-1.0, 1.0):
            hip = _xform(p, R, sc, sx * 0.10, 0.68 + y_off, 0.02)
            knee = _xform(p, R, sc, sx * 0.11, 0.64 + y_off, 0.28)
            draw_capsule_3d(fb, cam, hip, knee, 0.058 * sc, GEMMA["tights"], r1=0.052 * sc,
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.10)

    # --- 2. Navy Pleated A-Line Suspender Skirt + Crisp White Hem Stripe ---
    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc,
        y_bot=0.56 + y_off, y_top=0.96 + y_off, r_bot=0.295, r_top=0.140,
        base_col=skirt_col, dark_col=skirt_dark, stripe_col=stripe_col,
        ldir=ldir, point_lights=point_lights,
    )

    # --- 3. Crisp White Sailor Blouse + Navy Suspender Straps + Gold Diamond Buttons + Big Navy Bow ---
    t_bot = _xform(p, R, sc, 0.0, 0.96 + y_off, 0.0)
    t_top = _xform(p, R, sc, 0.0, 1.19 + y_off, 0.0)
    draw_capsule_3d(
        fb, cam, t_bot, t_top, 0.132 * sc, blouse_col, r1=0.148 * sc, color_b=blouse_sh,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.10,
    )
    # Sailor collar cape across shoulders (white with navy edge trim)
    if not fast:
        draw_ellipsoid_3d(
            fb, cam, _xform(p, R, sc, 0.0, 1.19 + y_off, -0.02),
            (0.185 * sc, 0.058 * sc, 0.155 * sc), GEMMA["beret"], rot=R,
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.12,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform(p, R, sc, 0.0, 1.20 + y_off, 0.00),
            (0.168 * sc, 0.052 * sc, 0.138 * sc), blouse_col, rot=R,
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.10,
        )
        # Twin navy suspender straps & tiny gold diamond waist buttons (matches ref #1 & #2!)
        for sx in (-0.078, 0.078):
            draw_capsule_3d(
                fb, cam,
                _xform(p, R, sc, sx, 0.95 + y_off, 0.118),
                _xform(p, R, sc, sx * 1.15, 1.19 + y_off, 0.105),
                0.019 * sc, skirt_dark,
                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.14,
            )
            draw_ellipsoid_3d(
                fb, cam, _xform(p, R, sc, sx, 0.94 + y_off, 0.142),
                (0.022 * sc, 0.024 * sc, 0.016 * sc), GEMMA["gold"], rot=R,
                mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.30, spec=0.65,
            )

    # Big iconic navy sailor chest ribbon bow
    bow_c = _xform(p, R, sc, 0.0, 1.115 + y_off, 0.152)
    if fast:
        draw_ellipsoid_3d(fb, cam, bow_c, (0.115 * sc, 0.048 * sc, 0.036 * sc), skirt_col, rot=R,
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.18)
    else:
        draw_ellipsoid_3d(fb, cam, bow_c, (0.036 * sc, 0.034 * sc, 0.032 * sc), skirt_dark, rot=R,
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.18)
        for sx in (-1.0, 1.0):
            draw_ellipsoid_3d(
                fb, cam, _xform(p, R, sc, sx * 0.068, 1.125 + y_off, 0.155),
                (0.064 * sc, 0.044 * sc, 0.028 * sc), skirt_col, rot=R,
                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.18,
            )
            draw_capsule_3d(
                fb, cam,
                _xform(p, R, sc, sx * 0.018, 1.10 + y_off, 0.154),
                _xform(p, R, sc, sx * 0.042, 1.02 + y_off, 0.155),
                0.022 * sc, skirt_dark, r1=0.018 * sc,
                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.16,
            )

    # Slender neck
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.20 + y_off, 0.0), _xform(p, R, sc, 0.0, head_y - 0.14, 0.0),
        0.052 * sc, GEMMA["skin_sh"], mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.06,
    )

    if out_k in ("snow", "winter", "campfire", "cozy", "kart", "racer"):
        _draw_scarf(fb, cam, p, R, sc, neck_y, GEMMA["accent2"], GEMMA["white"], hair_sway, t, ldir, point_lights)

    if backpack:
        _draw_randoseru(fb, cam, p, R, sc, y_off, ldir, point_lights)

    # --- 4. Puffy White Long-Sleeve Arms & Expressive Hands ---
    hand_worlds = []
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, is_pt = _resolve_arm_pose(spec, side, out_k, t, sh_y=1.16, sh_x=0.175)
        sh_l[1] += y_off
        el_l[1] += y_off
        hn_l[1] += y_off
        sh_w = _xform(p, R, sc, float(sh_l[0]), float(sh_l[1]), float(sh_l[2]))
        el_w = _xform(p, R, sc, float(el_l[0]), float(el_l[1]), float(el_l[2]))
        hn_w = _xform(p, R, sc, float(hn_l[0]), float(hn_l[1]), float(hn_l[2]))
        # Slightly billowy white sailor blouse sleeves narrowing nicely at the wrist cuff
        draw_capsule_3d(fb, cam, sh_w, el_w, 0.056 * sc, blouse_col, r1=0.062 * sc, color_b=blouse_sh,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.10)
        draw_capsule_3d(fb, cam, el_w, hn_w, 0.062 * sc, blouse_col, r1=0.044 * sc, color_b=blouse_sh,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.10)
        draw_ellipsoid_3d(fb, cam, hn_w, 0.042 * sc, GEMMA["skin"],
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.08)
        if is_pt:
            # Slender extended pointing index finger (iconic ref #2 gesture!)
            f_dir = hn_w - el_w
            fn = max(float(np.linalg.norm(f_dir)), 1e-4)
            f_tip = hn_w + (f_dir / F32(fn)) * F32(0.095 * sc)
            draw_capsule_3d(fb, cam, hn_w, f_tip, 0.018 * sc, GEMMA["skin"], r1=0.013 * sc,
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.08)
        hand_worlds.append(hn_w)

    if glowstick is not None and glowstick is not False:
        _draw_glowstick(fb, cam, hand_worlds[1], R, sc, glowstick)

    # --- 5. Refined Anime Head with Official Smug Sky-Blue Eyes & Wispy Cyan Bangs ---
    head_c = _xform(p, R, sc, 0.0, head_y, 0.0)
    draw_ellipsoid_3d(
        fb, cam, head_c, (0.255 * sc, 0.242 * sc, 0.240 * sc), GEMMA["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights,
        spec=0.08, surface_fn=_make_gemma_head_shader(expr),
        rim_color=GEMMA["hair_hi"], rim_strength=0.14,
    )

    # --- 6. Flowing Wavy Sky-Cyan Hair Cascading Loosely Down Back & Shoulders (NO TWIN-TAILS!) ---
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
    for idx_s, (sx, z_root, len_y, flare_x) in enumerate(strands):
        sw = float(hair_sway) + 0.045 * math.sin(t * 3.0 + idx_s * 0.85)
        h0 = _xform(p, R, sc, sx, head_y + 0.06, z_root)
        h2 = _xform(p, R, sc, sx * 1.18 + flare_x + sw * 0.48, head_y - len_y, z_root - 0.04 + wind_back * 1.25)
        if fast:
            draw_capsule_3d(fb, cam, h0, h2, 0.105 * sc, GEMMA["hair"], r1=0.052 * sc, color_b=GEMMA["hair_sh"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
        else:
            h1 = _xform(p, R, sc, sx * 1.12 + sw * 0.22, head_y - len_y * 0.48, z_root - 0.05 + wind_back * 0.55)
            c_top = GEMMA["hair_hi"] if idx_s in (1, 3) else GEMMA["hair"]
            draw_capsule_3d(fb, cam, h0, h1, 0.082 * sc, c_top, r1=0.086 * sc, color_b=GEMMA["hair"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.22)
            draw_capsule_3d(fb, cam, h1, h2, 0.082 * sc, GEMMA["hair"], r1=0.042 * sc, color_b=GEMMA["hair_sh"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)

    # --- 7. Deep Navy Beret + Tiny Top Nib + Crisp White-Rimmed 4-Color Google `G` Badge ---
    R_beret = R @ _rot_matrix(0.0, -0.24, 0.14)
    beret_c = _xform(p, R, sc, 0.015, head_y + 0.205, -0.055)
    # Thin crisp white inner headband rim peeking under front edge (matches ref #1 & #2!)
    draw_ellipsoid_3d(
        fb, cam, _xform(p, R, sc, 0.01, head_y + 0.175, -0.025),
        (0.285 * sc, 0.075 * sc, 0.265 * sc), GEMMA["white"], rot=R_beret,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.10,
    )
    # Main deep navy beret dome
    draw_ellipsoid_3d(
        fb, cam, beret_c, (0.335 * sc, 0.135 * sc, 0.315 * sc), GEMMA["beret"], rot=R_beret,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights,
        spec=0.16, rim_color=GEMMA["beret_hi"], rim_strength=0.20,
    )
    # Iconic tiny beret center nib on upper-back crown (visible in back turnaround ref #1!)
    nib_c = _xform(p, R, sc, 0.03, head_y + 0.325, -0.105)
    draw_ellipsoid_3d(fb, cam, nib_c, (0.030 * sc, 0.034 * sc, 0.030 * sc), GEMMA["navy_dark"],
                      mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights)

    # White-rimmed circular 4-color Google `G` badge clipped on her RIGHT temple (viewer's LEFT: lx < 0!)
    R_badge = R @ _rot_matrix(-0.28, -0.08, 0.10)
    badge_c = _xform(p, R, sc, -0.235, head_y + 0.145, 0.175)
    draw_ellipsoid_3d(
        fb, cam, badge_c, (0.088 * sc, 0.088 * sc, 0.032 * sc), GEMMA["white"], rot=R_badge,
        mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights,
        spec=0.35, surface_fn=_make_g_badge_shader(),
    )

    # --- 8. Optional Headphones / Goggles ---
    if headphones:
        _draw_headphones(fb, cam, p, R, sc, head_y, GEMMA["navy_dark"], GEMMA["accent"], ldir, point_lights)
    if goggles:
        _draw_goggles(fb, cam, p, R, sc, head_y, GEMMA["navy_dark"], GEMMA["accent"], ldir, point_lights)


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

    _, _, z_mid, ok = cam.project(_xform(p, R, sc, 0.0, 1.08 + y_off, 0.0))
    if not bool(ok) or float(z_mid) > 125.0:
        return

    ldir = normalize3(light_dir)
    pls = tuple((v3(pl[0]), v3(pl[1]), max(float(pl[2]) if len(pl) >= 3 else 12.0, 1e-3)) if not isinstance(pl, dict)
                else (v3(pl["pos"]), v3(pl["color"]), max(float(pl.get("radius", 12.0)), 1e-3)) for pl in point_lights) if point_lights else ()
    point_lights = pls
    fast = int(lod) <= 0
    # Neon-chan is Gemma's sleek slightly taller older sister (~1.77 height)
    head_y = 1.47 + y_off + float(head_bob)
    neck_y = 1.26 + y_off + float(head_bob) * 0.4

    # --- 1. Sleek Legs & Midnight Boots with Cyan/Pink Glowing Trim ---
    if not is_seated:
        stance_w = 0.13 if out_k in ("snow", "winter") else 0.095
        knee_z = 0.07 if out_k in ("snow", "winter") else 0.01
        for sx in (-1.0, 1.0):
            hip = _xform(p, R, sc, sx * stance_w, 0.70 + y_off, 0.0)
            ankle = _xform(p, R, sc, sx * (stance_w + 0.01), 0.08 + y_off, 0.01)
            sole_col = NEON["cyan"] if sx < 0 else NEON["pink"]
            if fast:
                draw_capsule_3d(fb, cam, hip, ankle, 0.056 * sc, NEON["jacket"], r1=0.048 * sc, color_b=sole_col,
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
            else:
                knee = _xform(p, R, sc, sx * (stance_w + 0.01), 0.37 + y_off, knee_z)
                draw_capsule_3d(fb, cam, hip, knee, 0.058 * sc, NEON["jacket"], r1=0.049 * sc,
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.15)
                draw_capsule_3d(fb, cam, knee, ankle, 0.050 * sc, NEON["outline"], r1=0.048 * sc,
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.35)
                draw_ellipsoid_3d(fb, cam, _xform(p, R, sc, sx * (stance_w + 0.01), 0.045 + y_off, 0.07),
                                  (0.055 * sc, 0.040 * sc, 0.092 * sc), sole_col, rot=R,
                                  mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.40)
    else:
        for sx in (-1.0, 1.0):
            hip = _xform(p, R, sc, sx * 0.10, 0.70 + y_off, 0.02)
            knee = _xform(p, R, sc, sx * 0.11, 0.66 + y_off, 0.29)
            draw_capsule_3d(fb, cam, hip, knee, 0.056 * sc, NEON["jacket"], r1=0.050 * sc,
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.18)

    # --- 2. Pleated Midnight Skirt + Sleek Tech-Streetwear Jacket ---
    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc,
        y_bot=0.61 + y_off, y_top=0.98 + y_off, r_bot=0.255, r_top=0.135,
        base_col=NEON["jacket_hi"], dark_col=NEON["skirt"], stripe_col=NEON["cyan"],
        ldir=ldir, point_lights=point_lights,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 0.98 + y_off, 0.0), _xform(p, R, sc, 0.0, 1.23 + y_off, 0.0),
        0.130 * sc, NEON["jacket"], r1=0.150 * sc, color_b=NEON["jacket_hi"],
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.22,
    )
    # Glowing electric cyan (left) & hot magenta (right) jacket lapels + choker
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, -0.115, 1.23 + y_off, 0.095), _xform(p, R, sc, -0.025, 1.02 + y_off, 0.148),
        0.024 * sc, NEON["cyan"], mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.58,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.115, 1.23 + y_off, 0.095), _xform(p, R, sc, 0.025, 1.02 + y_off, 0.148),
        0.024 * sc, NEON["pink"], mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.58,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.23 + y_off, 0.0), _xform(p, R, sc, 0.0, head_y - 0.14, 0.0),
        0.050 * sc, NEON["skin_sh"], mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.06,
    )
    if out_k in ("snow", "winter", "campfire", "cozy"):
        _draw_scarf(fb, cam, p, R, sc, neck_y, NEON["cyan"], NEON["pink"], hair_sway, t, ldir, point_lights)

    # --- 3. Sleek Arms ---
    hand_worlds = []
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, is_pt = _resolve_arm_pose(spec, side, out_k, t, sh_y=1.20, sh_x=0.175)
        sh_l[1] += y_off
        el_l[1] += y_off
        hn_l[1] += y_off
        sh_w = _xform(p, R, sc, float(sh_l[0]), float(sh_l[1]), float(sh_l[2]))
        el_w = _xform(p, R, sc, float(el_l[0]), float(el_l[1]), float(el_l[2]))
        hn_w = _xform(p, R, sc, float(hn_l[0]), float(hn_l[1]), float(hn_l[2]))
        cuff = NEON["cyan"] if side < 0 else NEON["pink"]
        draw_capsule_3d(fb, cam, sh_w, el_w, 0.050 * sc, NEON["jacket_hi"], r1=0.045 * sc,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.18)
        draw_capsule_3d(fb, cam, el_w, hn_w, 0.044 * sc, NEON["jacket"], r1=0.039 * sc, color_b=cuff,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.22)
        draw_ellipsoid_3d(fb, cam, hn_w, 0.040 * sc, NEON["skin"],
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.08)
        if is_pt:
            f_dir = hn_w - el_w
            fn = max(float(np.linalg.norm(f_dir)), 1e-4)
            f_tip = hn_w + (f_dir / F32(fn)) * F32(0.09 * sc)
            draw_capsule_3d(fb, cam, hn_w, f_tip, 0.017 * sc, NEON["skin"], r1=0.012 * sc,
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.08)
        hand_worlds.append(hn_w)

    if glowstick is not None and glowstick is not False:
        _draw_glowstick(fb, cam, hand_worlds[1], R, sc, NEON["pink"] if glowstick is True else glowstick)

    # --- 4. Refined Anime Head ---
    head_c = _xform(p, R, sc, 0.0, head_y, 0.0)
    draw_ellipsoid_3d(
        fb, cam, head_c, (0.250 * sc, 0.242 * sc, 0.240 * sc), NEON["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights,
        spec=0.09, surface_fn=_make_neon_head_shader(expr),
        rim_color=NEON["cyan"], rim_strength=0.18,
    )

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
    for idx_s, (sx, z_root, len_y, flare_x) in enumerate(n_strands):
        sw = float(hair_sway) + 0.045 * math.sin(t * 2.8 + idx_s * 0.8)
        h0 = _xform(p, R, sc, sx, head_y + 0.04, z_root)
        h2 = _xform(p, R, sc, sx * 1.14 + flare_x + sw * 0.50, head_y - len_y, z_root - 0.03 + wind_back * 1.3)
        if fast:
            draw_capsule_3d(fb, cam, h0, h2, 0.095 * sc, NEON["hair"], r1=0.044 * sc, color_b=NEON["hair_dark"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
        else:
            h1 = _xform(p, R, sc, sx * 1.08 + sw * 0.22, head_y - len_y * 0.48, z_root - 0.04 + wind_back * 0.6)
            c_top = NEON["hair_hi"] if idx_s in (1, 3) else NEON["hair"]
            draw_capsule_3d(fb, cam, h0, h1, 0.075 * sc, c_top, r1=0.072 * sc, color_b=NEON["hair"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.22)
            draw_capsule_3d(fb, cam, h1, h2, 0.070 * sc, NEON["hair"], r1=0.034 * sc, color_b=NEON["hair_dark"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)

    # Luminous electric cyan (left) & hot magenta (right) ribbons streaming over shoulders & back!
    for sx, rcol, rcol_hi in ((-1.0, NEON["cyan"], NEON["cyan_hi"]), (1.0, NEON["pink"], NEON["pink_hi"])):
        sw = float(hair_sway) + 0.06 * math.sin(t * 3.4 + sx * 1.2)
        r0 = _xform(p, R, sc, sx * 0.25, head_y + 0.05, -0.04)
        r2 = _xform(p, R, sc, sx * 0.32 + sw * 0.48, head_y - 0.58, -0.12 + wind_back * 1.2)
        if fast:
            draw_capsule_3d(fb, cam, r0, r2, 0.044 * sc, rcol_hi, r1=0.024 * sc, color_b=rcol,
                            mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.55)
        else:
            r1 = _xform(p, R, sc, sx * 0.29 + sw * 0.22, head_y - 0.26, -0.09 + wind_back * 0.55)
            draw_capsule_3d(fb, cam, r0, r1, 0.044 * sc, rcol_hi, r1=0.040 * sc, color_b=rcol,
                            mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.55)
            draw_capsule_3d(fb, cam, r1, r2, 0.038 * sc, rcol, r1=0.020 * sc, color_b=rcol_hi,
                            mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.55)

    # Dual cyan+magenta temple hair-clip
    draw_ellipsoid_3d(fb, cam, _xform(p, R, sc, 0.19, head_y + 0.14, 0.17), 0.040 * sc, NEON["cyan_hi"],
                      mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.6)
    draw_ellipsoid_3d(fb, cam, _xform(p, R, sc, 0.24, head_y + 0.10, 0.14), 0.042 * sc, NEON["pink"],
                      mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.6)

    if goggles:
        _draw_goggles(fb, cam, p, R, sc, head_y, NEON["jacket"], NEON["pink"], ldir, point_lights)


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
    return ang, rlen, ph, ztilt


_CLAUDE_ANG, _CLAUDE_LEN, _CLAUDE_PH, _CLAUDE_ZTILT = _init_claude_rays()


def _make_claude_face_shader(expr: str):
    """Cute dark-espresso mascot expressions right on Claude's luminous `#ffe2d2` core!"""
    core = CLAUDE["core"]
    dark = CLAUDE["eye_dark"]
    w = CLAUDE["white"]
    ex_k = (expr or "idle").strip().lower()

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.broadcast_to(core.reshape(1, 3), (n, 3)).copy()
        em = np.zeros((n, 3), F32)
        front = lz > F32(0.32)
        if not front.any():
            return out, em

        for sx in (-0.34, 0.34):
            ex = lx - F32(sx)
            ey = ly - F32(0.08)
            if ex_k in ("happy", "hype"):
                arc = front & (np.abs(ex) < F32(0.18)) & (np.abs(ey - (F32(0.06) - F32(2.4) * ex * ex)) < F32(0.055))
                out[arc] = dark
            elif ex_k == "sweat":
                # Tight stressed > < eyes trying his absolute best!
                sgn = F32(1.0) if sx < 0 else F32(-1.0)
                line_hi = np.abs(ey - (F32(0.01) - F32(0.75) * sgn * ex)) < F32(0.048)
                line_lo = np.abs(ey - (F32(-0.01) + F32(0.75) * sgn * ex)) < F32(0.048)
                sq = front & (np.abs(ex) < F32(0.16)) & (line_hi | line_lo)
                out[sq] = dark
            elif ex_k == "panic":
                # Hilarious wide panicked O O eyes with tiny pinprick pupils!
                r2 = (ex / F32(0.18)) ** 2 + (ey / F32(0.20)) ** 2
                ring = front & (r2 < F32(1.0))
                out[ring] = w
                rim = front & (r2 >= F32(0.68)) & (r2 < F32(1.05))
                pin = front & (r2 < F32(0.18))
                out[rim | pin] = dark
            elif ex_k == "awe":
                # Big warm sparkling peaceful wondering eyes!
                r2 = (ex / F32(0.15)) ** 2 + (ey / F32(0.18)) ** 2
                eye = front & (r2 < F32(1.0))
                out[eye] = dark
                sp1 = eye & (((ex + F32(0.045)) ** 2 + (ey - F32(0.055)) ** 2) < F32(0.055 ** 2))
                sp2 = eye & (((ex - F32(0.045)) ** 2 + (ey + F32(0.045)) ** 2) < F32(0.035 ** 2))
                out[sp1 | sp2] = w
                em[sp1 | sp2] = w * F32(0.55)
            else:
                # Cute expressive dark oval eyes (with angled determined brows if focused)
                r2 = (ex / F32(0.13)) ** 2 + (ey / F32(0.16)) ** 2
                eye = front & (r2 < F32(1.0))
                if ex_k in ("focused", "determined", "drive"):
                    brow = front & (np.abs(ex) < F32(0.18)) & (np.abs(ey - (F32(0.18) - F32(0.55) * (F32(sx) / F32(0.34)) * ex)) < F32(0.045))
                    out[brow] = dark
                out[eye] = dark
                sp = eye & (((ex + F32(0.04)) ** 2 + (ey - F32(0.05)) ** 2) < F32(0.045 ** 2))
                out[sp] = w

        # Expressive mouth at (0, -0.28)
        mx = lx
        my = ly + F32(0.28)
        if ex_k == "panic":
            om = front & (((mx / F32(0.16)) ** 2 + (my / F32(0.18)) ** 2) < F32(1.0))
            out[om] = dark
        elif ex_k == "sweat":
            # Squiggly tense mouth!
            sq_m = front & (np.abs(mx) < F32(0.22)) & (np.abs(my - F32(0.045) * np.sin(mx * F32(28.0))) < F32(0.042))
            out[sq_m] = dark
        elif ex_k == "awe":
            # Soft serene wondering little 'o'
            om = front & (((mx / F32(0.085)) ** 2 + (my / F32(0.095)) ** 2) < F32(1.0))
            out[om] = dark
        elif ex_k in ("focused", "determined"):
            grit = front & (np.abs(mx) < F32(0.18)) & (np.abs(my) < F32(0.042))
            out[grit] = dark
        else:
            sm = front & (np.abs(mx) < F32(0.18)) & (np.abs(my - F32(0.05) * (mx / F32(0.18)) ** 2 + F32(0.02)) < F32(0.042))
            out[sm] = dark

        return out, em

    return surface_fn


def _resolve_claude_arm(spec, side: int, t: float, sh_y: float):
    """Resolve stick-body Claude's arm into `(shoulder, elbow, hand, stick_dir_local)`."""
    sh = np.array([side * 0.14, sh_y, 0.0], F32)
    if spec is None:
        spec = "bob"
    if isinstance(spec, str):
        s = spec.lower()
        if s == "drum_up":
            elb = sh + np.array([side * 0.16, 0.05, 0.16], F32)
            hnd = elb + np.array([-side * 0.02, 0.24, 0.16], F32)
            return sh, elb, hnd, np.array([-side * 0.10, 0.28, 0.45], F32)
        if s == "drum_hit":
            elb = sh + np.array([side * 0.14, -0.10, 0.20], F32)
            hnd = elb + np.array([-side * 0.05, -0.10, 0.24], F32)
            return sh, elb, hnd, np.array([-side * 0.12, -0.14, 0.48], F32)
        if s == "drum_wide":
            elb = sh + np.array([side * 0.26, 0.06, 0.14], F32)
            hnd = elb + np.array([side * 0.18, 0.10, 0.20], F32)
            return sh, elb, hnd, np.array([side * 0.22, 0.02, 0.44], F32)
        if s == "panic":
            fl = math.sin(t * 24.0 + side * 2.2)
            elb = sh + np.array([side * 0.20, 0.04 + 0.10 * fl, 0.18], F32)
            hnd = elb + np.array([side * 0.06 * fl, 0.12 + 0.20 * fl, 0.20], F32)
            return sh, elb, hnd, np.array([side * 0.08 * fl, 0.18 * fl, 0.48], F32)
        if s == "steer":
            elb = sh + np.array([side * 0.07, -0.06, 0.20], F32)
            hnd = elb + np.array([-side * 0.04, 0.02, 0.22], F32)
            return sh, elb, hnd, np.array([0.0, 0.0, 0.3], F32)
        if s == "wave":
            sw = 0.12 * math.sin(t * 7.5 + side)
            elb = sh + np.array([side * 0.18, 0.12, 0.10], F32)
            hnd = elb + np.array([side * (0.06 + sw), 0.22, 0.08], F32)
            return sh, elb, hnd, np.array([0.0, 0.3, 0.2], F32)
        if s == "toast":
            bob = 0.045 * math.sin(t * 5.6 + side * 0.6)
            elb = sh + np.array([side * 0.12, -0.04 + bob * 0.4, 0.18], F32)
            hnd = elb + np.array([-side * 0.06, 0.18 + bob, 0.16], F32)
            return sh, elb, hnd, np.array([0.0, 0.25, 0.20], F32)
        if s == "hold_gift":
            bob = 0.028 * math.sin(t * 6.2)
            elb = sh + np.array([side * 0.10, -0.14 + bob * 0.5, 0.15], F32)
            hnd = np.array([side * 0.13, sh_y - 0.14 + bob, 0.30], F32)
            return sh, elb, hnd, np.array([0.0, 0.0, 0.25], F32)
        if s == "reach_up":
            sw = 0.04 * math.sin(t * 3.8 + side)
            elb = sh + np.array([side * 0.13, 0.18, 0.14], F32)
            hnd = elb + np.array([-side * 0.02 + sw, 0.24, 0.15], F32)
            return sh, elb, hnd, np.array([0.0, 0.35, 0.25], F32)
        if s == "clasp":
            breathe = 0.014 * math.sin(t * 2.2)
            elb = sh + np.array([side * 0.10, -0.15, 0.13], F32)
            hnd = np.array([side * 0.03, sh_y - 0.14 + breathe, 0.24], F32)
            return sh, elb, hnd, np.array([0.0, 0.0, 0.20], F32)
        if s == "tangled":
            # Hilarious awkward wobbling arms tangled in fairy lights on the step-ladder!
            wob = math.sin(t * 8.5 + side * 1.9)
            elb = sh + np.array([side * (0.22 + 0.05 * wob), 0.06 + 0.08 * wob, 0.14], F32)
            hnd = elb + np.array([side * (0.14 - 0.06 * wob), 0.10 - 0.10 * wob, 0.14 + 0.06 * wob], F32)
            return sh, elb, hnd, np.array([side * 0.2, 0.15 * wob, 0.30], F32)
        if s == "bat_paw":
            ph = t * 7.8 + (0.0 if side < 0 else math.pi)
            elb = sh + np.array([side * 0.14, -0.04, 0.17], F32)
            hnd = elb + np.array([side * 0.05 + 0.10 * math.sin(ph), 0.06 - 0.06 * abs(math.sin(ph)), 0.18], F32)
            return sh, elb, hnd, np.array([0.0, 0.0, 0.30], F32)
        # Default "bob" / "rest"
        bob = 0.07 * math.sin(t * 5.2 + side * 1.4)
        elb = sh + np.array([side * 0.14, -0.12 + bob * 0.5, 0.12], F32)
        hnd = elb + np.array([side * 0.04, -0.02 + bob, 0.18], F32)
        return sh, elb, hnd, np.array([0.0, 0.1, 0.35], F32)

    # Numeric tuple (pitch, spread[, bend])
    pitch = float(spec[0]) if len(spec) >= 1 else 0.0
    spread = float(spec[1]) if len(spec) >= 2 else 0.30
    bend = float(spec[2]) if len(spec) >= 3 else 0.40
    u_dir = np.array(
        [side * math.sin(spread), -math.cos(pitch) * math.cos(spread), math.sin(pitch) * math.cos(spread)],
        F32,
    )
    elb = sh + u_dir * F32(0.24)
    p2 = pitch + bend
    s2 = max(0.0, spread - 0.12)
    f_dir = np.array([side * math.sin(s2), -math.cos(p2) * math.cos(s2), math.sin(p2) * math.cos(s2)], F32)
    hnd = elb + f_dir * F32(0.23)
    return sh, elb, hnd, (f_dir * F32(0.45))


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
    ldir = normalize3(light_dir)
    if point_lights:
        point_lights = tuple(
            (v3(pl[0]), v3(pl[1]), max(float(pl[2]) if len(pl) >= 3 else 12.0, 1e-3))
            if not isinstance(pl, dict)
            else (v3(pl["pos"]), v3(pl["color"]), max(float(pl.get("radius", 12.0)), 1e-3))
            for pl in point_lights
        )
    fast = int(lod) <= 0

    if stick_body:
        head_y = 1.06 if seated else 1.38
        cen = _xform(base_pos, R, sc, 0.0, head_y, 0.0)
        head_sc = sc * 0.76
    else:
        head_y = 0.0
        cen = base_pos
        head_sc = sc

    sx, sy, depth, ok = cam.project(cen)
    if not bool(ok) or float(depth) > 130.0:
        return

    en = float(np.clip(energy, 0.0, 1.5))
    pu = float(np.clip(pulse, 0.0, 1.5))
    breathe = 1.0 + 0.05 * math.sin(t * 2.4) + 0.12 * pu
    spin = 0.32 * t + 0.22 * math.sin(t * 0.7)
    em_boost = F32(0.55 + 0.35 * en + 0.42 * pu)

    # --- Optional Charming Stick Body, Legs, Arms & Drumsticks ---
    if stick_body:
        pelvis_y = 0.48 if seated else 0.64
        sh_y = head_y - 0.28
        pelvis = _xform(base_pos, R, sc, 0.0, pelvis_y, 0.0)
        sh_mid = _xform(base_pos, R, sc, 0.0, sh_y, 0.0)
        neck_top = _xform(base_pos, R, sc, 0.0, head_y - 0.12, 0.0)

        # Sleek stick spine, pelvis bar & collar crossbar
        draw_capsule_3d(fb, cam, pelvis, neck_top, 0.040 * sc, CLAUDE["stick"], r1=0.036 * sc, color_b=CLAUDE["stick_hi"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.25)
        draw_capsule_3d(
            fb, cam,
            _xform(base_pos, R, sc, -0.10, pelvis_y, 0.01),
            _xform(base_pos, R, sc,  0.10, pelvis_y, 0.01),
            0.034 * sc, CLAUDE["stick"],
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.22,
        )
        draw_capsule_3d(
            fb, cam,
            _xform(base_pos, R, sc, -0.14, sh_y, 0.0),
            _xform(base_pos, R, sc, 0.14, sh_y, 0.0),
            0.032 * sc, CLAUDE["stick"],
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.25,
        )

        # Articulated stick legs (pumping on kick/hi-hat pedals when seated!)
        if seated:
            for side in (-1.0, 1.0):
                kick_pump = (0.09 * pu) if side > 0 else (0.04 * math.sin(t * 8.0))
                hip = _xform(base_pos, R, sc, side * 0.10, pelvis_y, 0.02)
                knee = _xform(base_pos, R, sc, side * 0.18, pelvis_y + 0.03 + kick_pump * 0.4, 0.30)
                foot = _xform(base_pos, R, sc, side * 0.18, 0.07 + kick_pump, 0.36)
                draw_capsule_3d(fb, cam, hip, knee, 0.034 * sc, CLAUDE["stick"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
                draw_capsule_3d(fb, cam, knee, foot, 0.030 * sc, CLAUDE["stick"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
                draw_ellipsoid_3d(fb, cam, foot + F32(sc) * (R @ np.array([0.0, -0.02, 0.05], F32)),
                                  (0.042 * sc, 0.030 * sc, 0.068 * sc), CLAUDE["edge"], rot=R,
                                  mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.28)
        else:
            for side in (-1.0, 1.0):
                hip = _xform(base_pos, R, sc, side * 0.08, pelvis_y, 0.0)
                foot = _xform(base_pos, R, sc, side * 0.11, 0.05, 0.02)
                if fast:
                    draw_capsule_3d(fb, cam, hip, foot, 0.032 * sc, CLAUDE["stick"], color_b=CLAUDE["edge"],
                                    mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
                else:
                    knee = _xform(base_pos, R, sc, side * 0.10, 0.34, 0.03)
                    draw_capsule_3d(fb, cam, hip, knee, 0.034 * sc, CLAUDE["stick"],
                                    mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
                    draw_capsule_3d(fb, cam, knee, foot, 0.030 * sc, CLAUDE["stick"],
                                    mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.20)
                    draw_ellipsoid_3d(fb, cam, foot + F32(sc) * (R @ np.array([0.0, -0.01, 0.04], F32)),
                                      (0.040 * sc, 0.028 * sc, 0.065 * sc), CLAUDE["edge"], rot=R,
                                      mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.28)

        # Articulated stick arms + optional wooden drumsticks!
        for side, spec in ((-1, arm_l), (1, arm_r)):
            sh_l, el_l, hn_l, st_dir = _resolve_claude_arm(spec, side, t, sh_y)
            sh_w = _xform(base_pos, R, sc, float(sh_l[0]), float(sh_l[1]), float(sh_l[2]))
            el_w = _xform(base_pos, R, sc, float(el_l[0]), float(el_l[1]), float(el_l[2]))
            hn_w = _xform(base_pos, R, sc, float(hn_l[0]), float(hn_l[1]), float(hn_l[2]))
            draw_capsule_3d(fb, cam, sh_w, el_w, 0.030 * sc, CLAUDE["stick"], color_b=CLAUDE["stick_hi"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.22)
            draw_capsule_3d(fb, cam, el_w, hn_w, 0.027 * sc, CLAUDE["stick_hi"], color_b=CLAUDE["edge"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.22)
            draw_ellipsoid_3d(fb, cam, hn_w, 0.038 * sc, CLAUDE["color"],
                              mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.25, emissive=0.18)
            if drumsticks:
                tip = hn_w + F32(sc) * (R @ st_dir)
                butt = hn_w - F32(sc * 0.22) * (R @ st_dir)
                draw_capsule_3d(fb, cam, butt, tip, 0.016 * sc, CLAUDE["wood"], r1=0.010 * sc, color_b=CLAUDE["wood_tip"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=point_lights, spec=0.35, emissive=0.12)
                draw_ellipsoid_3d(fb, cam, tip, 0.018 * sc, CLAUDE["wood_tip"],
                                  mat_id=MAT_GLOW, light_dir=ldir, point_lights=point_lights, emissive=0.25)
                if en > 0.65 or (expr and expr.lower() in ("panic", "sweat")):
                    # Comic fast-drumming stick motion-blur ghost!
                    tip_ghost = hn_w + F32(sc) * (R @ (st_dir + np.array([0.0, 0.16, -0.05], F32)))
                    draw_line_3d(fb, cam, hn_w, tip_ghost, CLAUDE["wood_tip"], width_px=1.1,
                                 mat_id=MAT_GLOW, additive=True, alpha=0.42)

    # --- 1. Soft Warm Radial Aura ---
    aura_r = cam.pixel_radius(0.74 * head_sc * breathe, depth)
    fb.get_stamper().soft_splat(
        fb,
        sx,
        sy,
        depth + F32(0.18 * head_sc),
        aura_r,
        CLAUDE["color"] * F32(0.30 + 0.24 * en + 0.24 * pu),
        additive=True,
        mat_id=MAT_GLOW,
    )

    # --- 2. Central Glowing Core Orb (with optional expressive mascot face!) ---
    ex_k = (expr or "idle").strip().lower()
    use_core_face = (not visor) and (stick_body or ex_k in ("focused", "sweat", "panic", "happy", "hype", "awe"))
    core_r = (0.24 if use_core_face else 0.21) * head_sc * breathe
    draw_ellipsoid_3d(
        fb,
        cam,
        cen,
        core_r,
        CLAUDE["core"],
        rot=R,
        mat_id=MAT_GLOW if not use_core_face else MAT_CHAR,
        light_dir=ldir,
        point_lights=point_lights,
        spec=0.22,
        emissive=em_boost * F32(0.45 if use_core_face else 0.92),
        surface_fn=_make_claude_face_shader(ex_k) if use_core_face else None,
    )

    # --- 3. Eleven Sculpted 3D Tapered Terracotta Rays ---
    c_spin, s_spin = math.cos(spin), math.sin(spin)
    for i in range(11):
        a = float(_CLAUDE_ANG[i])
        ca, sa = math.cos(a), math.sin(a)
        lx = ca * c_spin - sa * s_spin
        ly = ca * s_spin + sa * c_spin
        lz = float(_CLAUDE_ZTILT[i])
        nrm = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / nrm, ly / nrm, lz / nrm

        ray_l = float(_CLAUDE_LEN[i]) * 0.62 * head_sc * breathe * (1.0 + 0.06 * math.sin(t * 5.0 + float(_CLAUDE_PH[i])))
        p_in = cen + F32(core_r * 0.62) * (R @ np.array([lx, ly, lz], F32))
        p_out = cen + F32(ray_l) * (R @ np.array([lx, ly, lz], F32))
        draw_capsule_3d(
            fb,
            cam,
            p_in,
            p_out,
            0.072 * head_sc * breathe,
            CLAUDE["color"],
            r1=0.024 * head_sc,
            color_b=CLAUDE["edge"],
            mat_id=MAT_GLOW,
            light_dir=ldir,
            point_lights=point_lights,
            spec=0.20,
            emissive=em_boost * F32(0.68),
        )

    view_z = abs(float(np.dot(cam.pos - cen, R[:, 2])) / max(float(np.linalg.norm(cam.pos - cen)), 1e-4))
    if not fast and view_z < 0.72 and not visor:
        for sz in (-1.0, 1.0):
            p_out = cen + F32(0.38 * head_sc * breathe) * (R @ np.array([0.0, 0.0, sz], F32))
            draw_capsule_3d(
                fb,
                cam,
                cen,
                p_out,
                0.064 * head_sc * breathe,
                CLAUDE["core"],
                r1=0.024 * head_sc,
                color_b=CLAUDE["color"],
                mat_id=MAT_GLOW,
                light_dir=ldir,
                emissive=em_boost * F32(0.75),
            )

    # --- 4. Optional Kart/Snowboard Visor ---
    if visor:
        vis_c = cen + F32(0.18 * head_sc) * (R @ np.array([0.0, 0.02, 1.0], F32))
        draw_ellipsoid_3d(
            fb, cam, vis_c, (0.17 * head_sc, 0.075 * head_sc, 0.06 * head_sc), CLAUDE["visor"], rot=R,
            mat_id=MAT_CHAR, light_dir=ldir, spec=0.85,
        )
        for ex in (-0.065, 0.065):
            ep = cen + F32(head_sc) * (R @ np.array([ex, 0.02, 0.225], F32))
            draw_ellipsoid_3d(
                fb, cam, ep, (0.032 * head_sc, 0.038 * head_sc, 0.025 * head_sc), CLAUDE["white"], rot=R,
                mat_id=MAT_GLOW, light_dir=ldir, emissive=0.95,
            )

    # --- 5. Comic Flying Anime Sweat Drops (`sweat > 0.0`) ---
    sw_lvl = float(np.clip(sweat, 0.0, 1.5))
    if sw_lvl > 0.05:
        n_drops = 3 if sw_lvl > 0.7 else (2 if sw_lvl > 0.35 else 1)
        for di in range(n_drops):
            ph = (t * 2.4 + di * 0.37) % 1.0
            side_d = -1.0 if di % 2 == 0 else 1.0
            dx = side_d * (0.36 + 0.32 * ph)
            dy = 0.28 + 0.26 * ph - 0.42 * ph * ph
            dz = 0.14
            dp = cen + F32(head_sc) * (R @ np.array([dx, dy, dz], F32))
            dr = (0.052 + 0.018 * sw_lvl) * head_sc * (1.0 - 0.35 * ph)
            # Teardrop sweat bead
            tail = cen + F32(head_sc) * (R @ np.array([dx - side_d * 0.07, dy + 0.06, dz], F32))
            draw_capsule_3d(
                fb, cam, tail, dp, dr * 0.45, CLAUDE["white"], r1=dr, color_b=CLAUDE["sweat"],
                mat_id=MAT_GLOW, light_dir=ldir, emissive=0.65, spec=0.8,
            )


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
