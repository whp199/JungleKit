# SPDX-License-Identifier: AGPL-3.0-or-later
"""Five additional LLM-tan 3D characters re-exported by `_characters.py`:

  - Mini-chan (`MINI`, `draw_mini_3d`): split jet-black / snowy-white short bob,
    emerald-green eyes, black/white track jacket with turquoise/teal piping.
  - Inky (`INKY`, `draw_inky_3d`): glossy jet-black hair, amethyst-violet eyes,
    lavender-grey zip top, dark pleated skirt, glossy dripping black-ink legs & puddle.
  - Chonk (`CHONK`, `draw_chonk_3d`): fiery ginger-orange messy hair + fluffy cat
    ears, golden-amber eyes, red collar with gold bell, orange-gold pixel mosaic.
  - Kimi-chan (`KIMI`, `draw_kimi_3d`): long flowing platinum silver-white hair,
    warm beaming smile, sleek black & white stage outfit with striped sash ribbon.
  - Dipsy (`DIPSY`, `draw_dipsy_3d`): twin espresso-black Chinese buns with
    royal-blue/white hair flowers & gold tassels, round wire-frame glasses,
    royal-blue & gold wave qipao dress.

All five share the exact calling convention of `draw_gemma_3d` / `draw_neon_3d`
(`pos` = ground/feet, `yaw=0` faces `+Z`, `lod=1` full detail / `lod=0` fast
concert mode for rendering all 7 LLM-tans simultaneously at 30+ FPS).
"""

from __future__ import annotations

import math

import numpy as np

from ._gfx3d import (
    F32,
    MAT_CHAR,
    MAT_GLOW,
    Camera3D,
    FrameBuffer3D,
    draw_capsule_3d,
    draw_ellipsoid_3d,
    hex_rgb,
    normalize3,
    v3,
)

# -----------------------------------------------------------------------------
# Exact reference palettes for Mini-chan, Inky, Chonk, Kimi-chan, Dipsy
# -----------------------------------------------------------------------------
MINI = {
    "accent": hex_rgb("#26d9cf"),
    "accent2": hex_rgb("#44d668"),
    "hair_black": hex_rgb("#161924"),
    "hair_black_hi": hex_rgb("#353c52"),
    "hair_white": hex_rgb("#f4f7ff"),
    "hair_white_sh": hex_rgb("#c5cfe3"),
    "skin": hex_rgb("#fff3ec"),
    "skin_sh": hex_rgb("#edd0c4"),
    "blush": hex_rgb("#ffabb8"),
    "eye_hi": hex_rgb("#44e070"),
    "eye_lo": hex_rgb("#1b8c42"),
    "eye_dark": hex_rgb("#131820"),
    "white": hex_rgb("#ffffff"),
    "jacket": hex_rgb("#191d28"),
    "jacket_hi": hex_rgb("#2f3548"),
    "teal": hex_rgb("#26d9cf"),
    "mouth": hex_rgb("#d67888"),
    "mouth_deep": hex_rgb("#8c394b"),
}

INKY = {
    "accent": hex_rgb("#9b59ff"),
    "accent2": hex_rgb("#c8cad8"),
    "hair": hex_rgb("#161520"),
    "hair_hi": hex_rgb("#3e3858"),
    "skin": hex_rgb("#fff2ee"),
    "skin_sh": hex_rgb("#ead0cc"),
    "blush": hex_rgb("#f7a8c2"),
    "eye_hi": hex_rgb("#b378ff"),
    "eye_lo": hex_rgb("#6528c4"),
    "eye_dark": hex_rgb("#141020"),
    "white": hex_rgb("#ffffff"),
    "top": hex_rgb("#c8cad8"),
    "top_sh": hex_rgb("#9b9eb2"),
    "charcoal": hex_rgb("#22212c"),
    "skirt": hex_rgb("#181720"),
    "violet": hex_rgb("#9b59ff"),
    "ink": hex_rgb("#0c0c12"),
    "ink_hi": hex_rgb("#3a3852"),
    "mouth": hex_rgb("#c86e8e"),
    "mouth_deep": hex_rgb("#7e3050"),
}

CHONK = {
    "accent": hex_rgb("#ff7a26"),
    "accent2": hex_rgb("#ffd23f"),
    "hair": hex_rgb("#f55d14"),
    "hair_hi": hex_rgb("#ff9436"),
    "hair_sh": hex_rgb("#b8320c"),
    "ear_inner": hex_rgb("#ffe9d8"),
    "skin": hex_rgb("#fff1e6"),
    "skin_sh": hex_rgb("#ecc8b4"),
    "blush": hex_rgb("#ffa08c"),
    "eye_hi": hex_rgb("#ffc838"),
    "eye_lo": hex_rgb("#d47110"),
    "eye_dark": hex_rgb("#24140d"),
    "white": hex_rgb("#ffffff"),
    "red": hex_rgb("#d92626"),
    "gold": hex_rgb("#ffd23f"),
    "orange": hex_rgb("#ff6e1f"),
    "crimson": hex_rgb("#b8251e"),
    "mouth": hex_rgb("#e67268"),
    "mouth_deep": hex_rgb("#96352e"),
}

KIMI = {
    "accent": hex_rgb("#e8eefc"),
    "accent2": hex_rgb("#222634"),
    "hair": hex_rgb("#e4eaf6"),
    "hair_hi": hex_rgb("#ffffff"),
    "hair_sh": hex_rgb("#aeb8ce"),
    "skin": hex_rgb("#fff3ec"),
    "skin_sh": hex_rgb("#eed0c4"),
    "blush": hex_rgb("#ffa8b4"),
    "eye_hi": hex_rgb("#9c867c"),
    "eye_lo": hex_rgb("#4c3d3a"),
    "eye_dark": hex_rgb("#1c171a"),
    "white": hex_rgb("#ffffff"),
    "black": hex_rgb("#171922"),
    "charcoal": hex_rgb("#2d3140"),
    "silver": hex_rgb("#cfd6e6"),
    "mouth": hex_rgb("#ee7d8d"),
    "mouth_deep": hex_rgb("#9c3c4c"),
}

DIPSY = {
    "accent": hex_rgb("#2463eb"),
    "accent2": hex_rgb("#f2c549"),
    "hair": hex_rgb("#1d181e"),
    "hair_hi": hex_rgb("#463a48"),
    "skin": hex_rgb("#fff2ea"),
    "skin_sh": hex_rgb("#ecd0c2"),
    "blush": hex_rgb("#ffa9b6"),
    "eye_hi": hex_rgb("#80563c"),
    "eye_lo": hex_rgb("#3e2618"),
    "eye_dark": hex_rgb("#1b1312"),
    "white": hex_rgb("#ffffff"),
    "blue": hex_rgb("#1b4cc4"),
    "blue_hi": hex_rgb("#3976f5"),
    "blue_dark": hex_rgb("#123182"),
    "gold": hex_rgb("#f2c549"),
    "glasses": hex_rgb("#4c3c34"),
    "mouth": hex_rgb("#e67b8c"),
    "mouth_deep": hex_rgb("#9a3c4e"),
}


def _prep_lights(light_dir, point_lights):
    ldir = normalize3(light_dir)
    if not point_lights:
        return ldir, ()
    pls = tuple(
        (v3(pl[0]), v3(pl[1]), max(float(pl[2]) if len(pl) >= 3 else 12.0, 1e-3))
        if not isinstance(pl, dict)
        else (v3(pl["pos"]), v3(pl["color"]), max(float(pl.get("radius", 12.0)), 1e-3))
        for pl in point_lights
    )
    return ldir, pls


def _helpers():
    # Lazy import avoids circular reference while sharing exact pose/skirt math
    from ._characters import _draw_pleated_skirt_3d, _resolve_arm_pose, _rot_matrix, _xform
    return _rot_matrix, _xform, _resolve_arm_pose, _draw_pleated_skirt_3d


# -----------------------------------------------------------------------------
# Generic clean anime head shader supporting split hair, glasses & expressions
# -----------------------------------------------------------------------------
def _make_llm_head_shader(
    skin,
    skin_sh,
    blush,
    eye_hi,
    eye_lo,
    eye_dark,
    white,
    mouth_col,
    mouth_deep,
    hair_l,
    hair_l_hi,
    hair_l_sh,
    expr: str,
    hair_r=None,
    hair_r_hi=None,
    hair_r_sh=None,
    glasses_col=None,
    eye_emissive: float = 0.25,
    cool_lids: bool = False,
):
    ex_k = (expr or "idle").strip().lower()
    split_hair = hair_r is not None

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)

        chin = np.clip((-ly - F32(0.38)) * F32(1.5), F32(0.0), F32(0.45))
        out[:] = skin * (F32(1.0) - chin[:, None]) + skin_sh * chin[:, None]

        bangs_y = F32(0.16) + F32(0.065) * np.cos(lx * F32(9.2)) - F32(0.05) * (lx * lx)
        side_lock_x = F32(0.66) - F32(0.10) * np.maximum(-ly, F32(0.0))
        is_hair = (
            (lz < F32(0.24))
            | (ly > bangs_y)
            | ((np.abs(lx) > side_lock_x) & (lz < F32(0.75)) & (ly > F32(-0.72)))
        )

        if is_hair.any():
            strands = F32(0.5) + F32(0.5) * np.sin(np.arctan2(lx, lz) * F32(18.0))
            ring = np.exp(-np.square((ly - F32(0.38)) * F32(4.5))) * (F32(0.65) + F32(0.35) * strands)
            low_sh = np.clip((-ly - F32(0.04)) * F32(1.4), F32(0.0), F32(0.62))
            if split_hair:
                is_r = lx >= F32(0.0)
                hb = np.where(is_r[:, None], hair_r, hair_l)
                hhi = np.where(is_r[:, None], hair_r_hi, hair_l_hi)
                hsh = np.where(is_r[:, None], hair_r_sh, hair_l_sh)
                hc = hb * (F32(1.0) - low_sh[:, None]) + hsh * low_sh[:, None]
                hc = hc * (F32(1.0) - ring[:, None] * F32(0.55)) + hhi * (ring[:, None] * F32(0.55))
            else:
                hc = hair_l * (F32(1.0) - low_sh[:, None]) + hair_l_sh * low_sh[:, None]
                hc = hc * (F32(1.0) - ring[:, None] * F32(0.58)) + hair_l_hi * (ring[:, None] * F32(0.58))
            out[is_hair] = hc[is_hair]

        face = (~is_hair) & (lz > F32(0.28))
        if not face.any():
            return out, em

        # Blush
        b_l = ((lx + F32(0.42)) / F32(0.16)) ** 2 + ((ly + F32(0.23)) / F32(0.10)) ** 2
        b_r = ((lx - F32(0.42)) / F32(0.16)) ** 2 + ((ly + F32(0.23)) / F32(0.10)) ** 2
        bw = np.exp(-np.minimum(b_l, b_r) * F32(1.45)) * F32(0.56) * face
        out = out * (F32(1.0) - bw[:, None]) + blush * bw[:, None]

        # Eyes
        use_lids = cool_lids or ex_k in ("smug", "tease", "focused")
        for side_x in (-0.30, 0.30):
            ex = lx - F32(side_x)
            ey = ly + F32(0.05)

            if ex_k == "blink":
                arc = face & (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(-0.04) + F32(1.7) * ex * ex)) < F32(0.036))
                out[arc] = eye_dark
            elif ex_k in ("happy", "hype") or (ex_k == "wink" and side_x > 0.0):
                arc = face & (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(0.05) - F32(2.2) * ex * ex)) < F32(0.040))
                out[arc] = eye_dark
            else:
                ew = F32(0.175)
                eh = F32(0.135) if use_lids else F32(0.165)
                lid_y = F32(0.055) if use_lids else F32(0.11)
                r2_e = (ex / ew) ** 2 + (ey / eh) ** 2
                in_eye = face & (r2_e < F32(1.08)) & (ey < lid_y)
                if in_eye.any():
                    out[in_eye] = white
                    ir2 = (ex / F32(0.115)) ** 2 + ((ey + F32(0.01)) / F32(0.125)) ** 2
                    iris = in_eye & (ir2 < F32(1.0))
                    if iris.any():
                        gt = np.clip((ey[iris] + F32(0.12)) / F32(0.22), F32(0.0), F32(1.0))[:, None]
                        ic = eye_hi * (F32(1.0) - gt * F32(0.72)) + eye_lo * (gt * F32(0.72))
                        pupil = iris & (((ex / F32(0.05)) ** 2 + ((ey + F32(0.005)) / F32(0.055)) ** 2) < F32(1.0))
                        out[iris] = ic
                        out[pupil] = eye_dark
                        if eye_emissive > 0.0:
                            em[iris] = eye_hi * F32(eye_emissive)
                    spark = in_eye & (((ex + F32(0.045)) ** 2 + (ey - F32(0.02)) ** 2) < F32(0.042 ** 2))
                    if ex_k == "awe":
                        spark2 = in_eye & (((ex - F32(0.045)) ** 2 + (ey + F32(0.035)) ** 2) < F32(0.030 ** 2))
                        spark = spark | spark2
                    out[spark] = white
                    em[spark] = white * F32(0.45 if ex_k == "awe" else 0.32)
                lash = face & (np.abs(ex) < F32(0.195)) & (ey >= lid_y - F32(0.024)) & (ey <= lid_y + F32(0.046))
                out[lash] = eye_dark

            # Optional iconic round wire-frame glasses (Dipsy!)
            if glasses_col is not None:
                gr = np.hypot(ex, ey)
                ring_g = (lz > F32(0.30)) & (gr >= F32(0.185)) & (gr <= F32(0.230))
                out[ring_g] = glasses_col

        if glasses_col is not None:
            bridge = (lz > F32(0.35)) & (np.abs(lx) <= F32(0.12)) & (np.abs(ly + F32(0.04)) < F32(0.025))
            out[bridge] = glasses_col

        # Mouth
        mx = lx
        my = ly + F32(0.35)
        if ex_k in ("talk", "happy", "hype", "sing", "smile"):
            mr2 = (mx / F32(0.125)) ** 2 + (my / F32(0.085)) ** 2
            in_m = face & (mr2 < F32(1.0))
            if in_m.any():
                out[in_m] = mouth_col
                out[in_m & (my > F32(0.01))] = mouth_deep
        elif ex_k == "awe":
            ar2 = (mx / F32(0.068)) ** 2 + (my / F32(0.058)) ** 2
            in_a = face & (ar2 < F32(1.0))
            if in_a.any():
                out[in_a] = mouth_col
        else:
            s_curve = F32(0.032) * (mx / F32(0.12)) ** 2 - F32(0.012)
            m_line = face & (np.abs(mx) < F32(0.125)) & (np.abs(my - s_curve) < F32(0.025))
            out[m_line] = mouth_col

        return out, em

    return surface_fn


# -----------------------------------------------------------------------------
# 1. Mini-chan (split black/white bob, emerald eyes, black/white/teal track jacket)
# -----------------------------------------------------------------------------
def draw_mini_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    scale: float = 1.0,
    outfit: str = "stage",
    expr: str = "idle",
    arm_l=None,
    arm_r=None,
    head_bob: float = 0.0,
    hair_sway: float = 0.0,
    light_dir=(0.45, 0.78, 0.43),
    point_lights=(),
    t: float = 0.0,
    seated: bool = False,
    lod: int = 1,
) -> None:
    """Draw Mini-chan: iconic split black/white bob, emerald eyes, black/white/teal sporty stage jacket."""
    _rot_matrix, _xform, _resolve_arm_pose, _draw_pleated_skirt_3d = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.34 if seated else 0.0
    _, _, z_mid, ok = cam.project(_xform(p, R, sc, 0.0, 1.05 + y_off, 0.0))
    if not bool(ok) or float(z_mid) > 125.0:
        return

    ldir, pls = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.44 + y_off + float(head_bob)

    # 1. Legs & black/teal athletic shoes
    if not seated:
        for sx in (-1.0, 1.0):
            hip = _xform(p, R, sc, sx * 0.095, 0.68 + y_off, 0.0)
            ankle = _xform(p, R, sc, sx * 0.10, 0.08 + y_off, 0.01)
            if fast:
                draw_capsule_3d(fb, cam, hip, ankle, 0.056 * sc, MINI["skin"], r1=0.044 * sc, color_b=MINI["jacket"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
            else:
                knee = _xform(p, R, sc, sx * 0.10, 0.36 + y_off, 0.02)
                draw_capsule_3d(fb, cam, hip, knee, 0.060 * sc, MINI["skin"], r1=0.050 * sc, color_b=MINI["skin_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
                draw_capsule_3d(fb, cam, knee, ankle, 0.048 * sc, MINI["skin"], r1=0.040 * sc, color_b=MINI["skin_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
                draw_ellipsoid_3d(fb, cam, _xform(p, R, sc, sx * 0.10, 0.045 + y_off, 0.065),
                                  (0.055 * sc, 0.042 * sc, 0.092 * sc), MINI["jacket"], rot=R,
                                  mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.32)
    else:
        for sx in (-1.0, 1.0):
            draw_capsule_3d(fb, cam, _xform(p, R, sc, sx * 0.10, 0.68 + y_off, 0.02),
                            _xform(p, R, sc, sx * 0.11, 0.64 + y_off, 0.28), 0.056 * sc, MINI["skin"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 2. Pleated black skirt with crisp teal hem stripe + sporty black/white/teal zip jacket
    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc, y_bot=0.60 + y_off, y_top=0.96 + y_off, r_bot=0.255, r_top=0.135,
        base_col=MINI["jacket_hi"], dark_col=MINI["jacket"], stripe_col=MINI["teal"],
        ldir=ldir, point_lights=pls,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 0.96 + y_off, 0.0), _xform(p, R, sc, 0.0, 1.21 + y_off, 0.0),
        0.135 * sc, MINI["jacket"], r1=0.155 * sc, color_b=MINI["jacket_hi"],
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.16,
    )
    # Crisp vertical white & teal sporty chest panel stripes (matches MM swimsuit/track jacket vibe!)
    for sx in (-0.095, 0.095):
        draw_capsule_3d(
            fb, cam, _xform(p, R, sc, sx, 0.96 + y_off, 0.125), _xform(p, R, sc, sx * 0.9, 1.19 + y_off, 0.122),
            0.024 * sc, MINI["teal"], color_b=MINI["white"],
            mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, emissive=0.35,
        )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.21 + y_off, 0.0), _xform(p, R, sc, 0.0, head_y - 0.14, 0.0),
        0.050 * sc, MINI["skin_sh"], mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.06,
    )

    # 3. Black track-jacket sleeves with white stripe accent
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose(spec, side, outfit, t, sh_y=1.18, sh_x=0.18)
        sh_w = _xform(p, R, sc, float(sh_l[0]), float(sh_l[1]) + y_off, float(sh_l[2]))
        el_w = _xform(p, R, sc, float(el_l[0]), float(el_l[1]) + y_off, float(el_l[2]))
        hn_w = _xform(p, R, sc, float(hn_l[0]), float(hn_l[1]) + y_off, float(hn_l[2]))
        draw_capsule_3d(fb, cam, sh_w, el_w, 0.056 * sc, MINI["jacket"], r1=0.054 * sc, color_b=MINI["white"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.16)
        draw_capsule_3d(fb, cam, el_w, hn_w, 0.052 * sc, MINI["jacket_hi"], r1=0.042 * sc, color_b=MINI["jacket"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.16)
        draw_ellipsoid_3d(fb, cam, hn_w, 0.040 * sc, MINI["skin"],
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 4. Head with sharp 50/50 split black/white hair & bright emerald eyes
    head_c = _xform(p, R, sc, 0.0, head_y, 0.0)
    draw_ellipsoid_3d(
        fb, cam, head_c, (0.252 * sc, 0.240 * sc, 0.238 * sc), MINI["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.09,
        surface_fn=_make_llm_head_shader(
            MINI["skin"], MINI["skin_sh"], MINI["blush"], MINI["eye_hi"], MINI["eye_lo"],
            MINI["eye_dark"], MINI["white"], MINI["mouth"], MINI["mouth_deep"],
            MINI["hair_black"], MINI["hair_black_hi"], MINI["hair_black"], expr,
            hair_r=MINI["hair_white"], hair_r_hi=MINI["white"], hair_r_sh=MINI["hair_white_sh"],
            eye_emissive=0.35, cool_lids=True,
        ),
        rim_color=MINI["teal"], rim_strength=0.14,
    )

    # 5. Short split black (viewer-left) & snowy-white (viewer-right) bob curving around jaw!
    bob_strands = (
        ((-0.21, -0.04, 0.27, MINI["hair_black"], MINI["hair_black_hi"]),
         (-0.09, -0.18, 0.29, MINI["hair_black"], MINI["hair_black_hi"]),
         ( 0.09, -0.18, 0.29, MINI["hair_white"], MINI["hair_white_sh"]),
         ( 0.21, -0.04, 0.27, MINI["hair_white"], MINI["hair_white_sh"]))
    )
    for idx_s, (sx, zr, ly, c1, c2) in enumerate(bob_strands):
        sw = float(hair_sway) * 0.4 + 0.02 * math.sin(t * 3.4 + idx_s)
        h0 = _xform(p, R, sc, sx, head_y + 0.06, zr)
        h1 = _xform(p, R, sc, sx * 0.96 + sw, head_y - ly, zr - 0.01)
        draw_capsule_3d(fb, cam, h0, h1, 0.088 * sc, c1, r1=0.056 * sc, color_b=c2,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.22)


# -----------------------------------------------------------------------------
# 2. Inky / Inkling (black hair, amethyst eyes, grey/violet zip top, DRIPPING INK LEGS!)
# -----------------------------------------------------------------------------
def draw_inky_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    scale: float = 1.0,
    outfit: str = "stage",
    expr: str = "idle",
    arm_l=None,
    arm_r=None,
    head_bob: float = 0.0,
    hair_sway: float = 0.0,
    light_dir=(0.45, 0.78, 0.43),
    point_lights=(),
    t: float = 0.0,
    seated: bool = False,
    lod: int = 1,
) -> None:
    """Draw Inky (Inkling): glossy jet-black hair, amethyst eyes, lavender-grey zip top,
    dark pleated skirt with violet stripe, and unmistakable dripping glossy black-ink lower body & puddle!"""
    _rot_matrix, _xform, _resolve_arm_pose, _draw_pleated_skirt_3d = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.30 if seated else 0.0
    _, _, z_mid, ok = cam.project(_xform(p, R, sc, 0.0, 1.05 + y_off, 0.0))
    if not bool(ok) or float(z_mid) > 125.0:
        return

    ldir, pls = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.45 + y_off + float(head_bob)

    # 1. UNMISTAKABLE Glossy Dripping Black-Ink Lower Body + Ink Puddle!
    puddle_c = _xform(p, R, sc, 0.0, 0.025, 0.0)
    draw_ellipsoid_3d(
        fb, cam, puddle_c, (0.28 * sc, 0.032 * sc, 0.25 * sc), INKY["ink"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls,
        spec=0.90, spec_power=48.0, rim_color=INKY["violet"], rim_strength=0.22,
    )
    # Tapered glossy liquid-ink central legs merging seamlessly into the ground puddle
    for sx in (-1.0, 1.0):
        top_i = _xform(p, R, sc, sx * 0.09, 0.66 + y_off, 0.0)
        mid_i = _xform(p, R, sc, sx * 0.035, 0.34 + y_off * 0.5, 0.01)
        bot_i = _xform(p, R, sc, sx * 0.018, 0.03, 0.0)
        draw_capsule_3d(fb, cam, top_i, mid_i, 0.072 * sc, INKY["ink"], r1=0.044 * sc, color_b=INKY["ink_hi"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.88, spec_power=44.0)
        draw_capsule_3d(fb, cam, mid_i, bot_i, 0.042 * sc, INKY["ink"], r1=0.022 * sc,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.88, spec_power=44.0)
    # Animated dripping ink tendrils & falling droplets around the skirt rim!
    n_drips = 2 if fast else 4
    for di in range(n_drips):
        ang = -0.8 + di * (1.6 / max(n_drips - 1, 1))
        dx = 0.21 * math.sin(ang) * (1.0 if di % 2 == 0 else -1.0)
        dz = 0.14 * math.cos(ang)
        ph = (t * 0.85 + di * 0.29) % 1.0
        drop_y = max(0.05, (0.60 + y_off) - ph * (0.55 + y_off))
        d_top = _xform(p, R, sc, dx, 0.62 + y_off, dz)
        d_tip = _xform(p, R, sc, dx * 0.88, max(0.32, 0.56 + y_off - 0.16 * ph), dz * 0.9)
        draw_capsule_3d(fb, cam, d_top, d_tip, 0.020 * sc, INKY["ink"], r1=0.014 * sc,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.85)
        draw_ellipsoid_3d(fb, cam, _xform(p, R, sc, dx * 0.82, drop_y, dz * 0.85),
                          (0.022 * sc, 0.032 * sc, 0.022 * sc), INKY["ink"],
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.90,
                          rim_color=INKY["violet"], rim_strength=0.25)

    # 2. Dark Pleated Skirt with Amethyst Violet Accent + Lavender-Grey Zip Top!
    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc, y_bot=0.58 + y_off, y_top=0.96 + y_off, r_bot=0.275, r_top=0.135,
        base_col=INKY["charcoal"], dark_col=INKY["skirt"], stripe_col=INKY["violet"],
        ldir=ldir, point_lights=pls,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 0.96 + y_off, 0.0), _xform(p, R, sc, 0.0, 1.22 + y_off, 0.0),
        0.134 * sc, INKY["top"], r1=0.150 * sc, color_b=INKY["top_sh"],
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.12,
    )
    # Violet center zipper stripe + high collar (matches Inkling ref!)
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.07 + y_off, 0.145), _xform(p, R, sc, 0.0, 1.24 + y_off, 0.112),
        0.018 * sc, INKY["violet"], mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, emissive=0.45,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.22 + y_off, 0.0), _xform(p, R, sc, 0.0, head_y - 0.14, 0.0),
        0.050 * sc, INKY["skin_sh"], mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.06,
    )

    # 3. Short-sleeve lavender-grey top + slender fair arms
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose(spec, side, outfit, t, sh_y=1.18, sh_x=0.175)
        sh_w = _xform(p, R, sc, float(sh_l[0]), float(sh_l[1]) + y_off, float(sh_l[2]))
        el_w = _xform(p, R, sc, float(el_l[0]), float(el_l[1]) + y_off, float(el_l[2]))
        hn_w = _xform(p, R, sc, float(hn_l[0]), float(hn_l[1]) + y_off, float(hn_l[2]))
        draw_capsule_3d(fb, cam, sh_w, el_w, 0.052 * sc, INKY["top"], r1=0.044 * sc, color_b=INKY["skin"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.10)
        draw_capsule_3d(fb, cam, el_w, hn_w, 0.042 * sc, INKY["skin"], r1=0.036 * sc, color_b=INKY["skin_sh"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
        draw_ellipsoid_3d(fb, cam, hn_w, 0.038 * sc, INKY["skin"],
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 4. Head + Glossy Jet-Black Hair & Luminous Amethyst-Violet Eyes
    head_c = _xform(p, R, sc, 0.0, head_y, 0.0)
    draw_ellipsoid_3d(
        fb, cam, head_c, (0.250 * sc, 0.240 * sc, 0.238 * sc), INKY["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.14,
        surface_fn=_make_llm_head_shader(
            INKY["skin"], INKY["skin_sh"], INKY["blush"], INKY["eye_hi"], INKY["eye_lo"],
            INKY["eye_dark"], INKY["white"], INKY["mouth"], INKY["mouth_deep"],
            INKY["hair"], INKY["hair_hi"], INKY["ink"], expr,
            eye_emissive=0.40,
        ),
        rim_color=INKY["violet"], rim_strength=0.16,
    )

    # Glossy straight black shoulder-length hair curtain
    strands = ((-0.18, -0.09, 0.44), (0.0, -0.19, 0.48), (0.18, -0.09, 0.44)) if fast else (
        (-0.20, -0.08, 0.43), (-0.10, -0.17, 0.47), (0.0, -0.20, 0.49), (0.10, -0.17, 0.47), (0.20, -0.08, 0.43)
    )
    for idx_s, (sx, zr, ly) in enumerate(strands):
        sw = float(hair_sway) * 0.6 + 0.03 * math.sin(t * 2.8 + idx_s)
        h0 = _xform(p, R, sc, sx, head_y + 0.05, zr)
        h1 = _xform(p, R, sc, sx * 1.06 + sw, head_y - ly, zr - 0.02)
        draw_capsule_3d(fb, cam, h0, h1, 0.078 * sc, INKY["hair"], r1=0.042 * sc, color_b=INKY["hair_hi"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.35)


# -----------------------------------------------------------------------------
# 3. Chonk (fiery orange messy hair + fluffy cat ears, gold bell collar, pixel mosaic!)
# -----------------------------------------------------------------------------
def _make_chonk_mosaic_shader(R: np.ndarray):
    """Energetic orange/gold/crimson pixelated mosaic athletic pattern (matches Chonk ref!)."""
    rx, rz = R[:, 0], R[:, 2]
    pal = np.stack((CHONK["gold"], CHONK["orange"], CHONK["hair"], CHONK["crimson"]), axis=0)

    def surface_fn(hv: np.ndarray, nrm: np.ndarray, col: np.ndarray):
        nx = nrm[:, 0] * rx[0] + nrm[:, 1] * rx[1] + nrm[:, 2] * rx[2]
        nz = nrm[:, 0] * rz[0] + nrm[:, 1] * rz[1] + nrm[:, 2] * rz[2]
        u = np.floor((np.arctan2(nx, nz) + F32(math.pi)) * F32(4.2)).astype(np.int32)
        v = np.floor(hv * F32(7.0)).astype(np.int32)
        h = (u * 73 + v * 137) & 3
        out = pal[h].copy()
        # Crisp crimson trim at top & bottom borders
        trim = (hv < F32(0.10)) | (hv > F32(0.92))
        out[trim] = CHONK["red"]
        return out

    return surface_fn


def draw_chonk_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    scale: float = 1.0,
    outfit: str = "stage",
    expr: str = "idle",
    arm_l=None,
    arm_r=None,
    head_bob: float = 0.0,
    hair_sway: float = 0.0,
    light_dir=(0.45, 0.78, 0.43),
    point_lights=(),
    t: float = 0.0,
    seated: bool = False,
    lod: int = 1,
) -> None:
    """Draw Chonk: fiery orange hair + fluffy cat ears, amber eyes, red collar with gold bell,
    and pixelated orange-gold-crimson mosaic athletic outfit."""
    _rot_matrix, _xform, _resolve_arm_pose, _ = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.34 if seated else 0.0
    _, _, z_mid, ok = cam.project(_xform(p, R, sc, 0.0, 1.05 + y_off, 0.0))
    if not bool(ok) or float(z_mid) > 125.0:
        return

    ldir, pls = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.44 + y_off + float(head_bob)
    mosaic_fn = _make_chonk_mosaic_shader(R)

    # 1. Athletic Legs & Sneakers
    if not seated:
        for sx in (-1.0, 1.0):
            hip = _xform(p, R, sc, sx * 0.105, 0.68 + y_off, 0.0)
            ankle = _xform(p, R, sc, sx * 0.11, 0.08 + y_off, 0.01)
            if fast:
                draw_capsule_3d(fb, cam, hip, ankle, 0.064 * sc, CHONK["skin"], r1=0.048 * sc, color_b=CHONK["red"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
            else:
                knee = _xform(p, R, sc, sx * 0.11, 0.36 + y_off, 0.02)
                draw_capsule_3d(fb, cam, hip, knee, 0.068 * sc, CHONK["skin"], r1=0.056 * sc, color_b=CHONK["skin_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
                draw_capsule_3d(fb, cam, knee, ankle, 0.054 * sc, CHONK["skin"], r1=0.044 * sc, color_b=CHONK["skin_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
                draw_ellipsoid_3d(fb, cam, _xform(p, R, sc, sx * 0.11, 0.045 + y_off, 0.065),
                                  (0.058 * sc, 0.044 * sc, 0.095 * sc), CHONK["red"], rot=R,
                                  mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.25)
    else:
        for sx in (-1.0, 1.0):
            draw_capsule_3d(fb, cam, _xform(p, R, sc, sx * 0.11, 0.68 + y_off, 0.02),
                            _xform(p, R, sc, sx * 0.14, 0.64 + y_off, 0.30), 0.064 * sc, CHONK["skin"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 2. Pixel-Mosaic Athletic Shorts & Crop Top + Iconic Red Collar & Gold Bell!
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 0.65 + y_off, 0.0), _xform(p, R, sc, 0.0, 0.90 + y_off, 0.0),
        0.205 * sc, CHONK["orange"], r1=0.148 * sc,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.12, surface_fn=mosaic_fn,
    )
    # Waist midriff + mosaic sporty top
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 0.89 + y_off, 0.0), _xform(p, R, sc, 0.0, 1.02 + y_off, 0.0),
        0.125 * sc, CHONK["skin"], r1=0.130 * sc,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.00 + y_off, 0.0), _xform(p, R, sc, 0.0, 1.18 + y_off, 0.0),
        0.142 * sc, CHONK["orange"], r1=0.156 * sc,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.12, surface_fn=mosaic_fn,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.18 + y_off, 0.0), _xform(p, R, sc, 0.0, head_y - 0.14, 0.0),
        0.052 * sc, CHONK["skin_sh"], mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.06,
    )
    # Red collar around neck + gleaming golden cat bell!
    draw_ellipsoid_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.24 + y_off, 0.005), (0.072 * sc, 0.028 * sc, 0.070 * sc),
        CHONK["red"], rot=R, mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.30,
    )
    draw_ellipsoid_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.205 + y_off, 0.095), 0.038 * sc, CHONK["gold"],
        mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, emissive=0.52, spec=0.80,
    )

    # 3. Energetic Arms + Signature Red Wristband on Right Wrist!
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose(spec, side, outfit, t, sh_y=1.16, sh_x=0.185)
        sh_w = _xform(p, R, sc, float(sh_l[0]), float(sh_l[1]) + y_off, float(sh_l[2]))
        el_w = _xform(p, R, sc, float(el_l[0]), float(el_l[1]) + y_off, float(el_l[2]))
        hn_w = _xform(p, R, sc, float(hn_l[0]), float(hn_l[1]) + y_off, float(hn_l[2]))
        draw_capsule_3d(fb, cam, sh_w, el_w, 0.048 * sc, CHONK["skin"], r1=0.044 * sc,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
        draw_capsule_3d(fb, cam, el_w, hn_w, 0.044 * sc, CHONK["skin"], r1=0.038 * sc,
                        color_b=CHONK["red"] if side < 0 else CHONK["skin_sh"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
        draw_ellipsoid_3d(fb, cam, hn_w, 0.042 * sc, CHONK["skin"],
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 4. Head + Fiery Orange Messy Short Hair + Golden-Amber Eyes
    head_c = _xform(p, R, sc, 0.0, head_y, 0.0)
    draw_ellipsoid_3d(
        fb, cam, head_c, (0.252 * sc, 0.240 * sc, 0.238 * sc), CHONK["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.09,
        surface_fn=_make_llm_head_shader(
            CHONK["skin"], CHONK["skin_sh"], CHONK["blush"], CHONK["eye_hi"], CHONK["eye_lo"],
            CHONK["eye_dark"], CHONK["white"], CHONK["mouth"], CHONK["mouth_deep"],
            CHONK["hair"], CHONK["hair_hi"], CHONK["hair_sh"], expr,
            eye_emissive=0.35,
        ),
        rim_color=CHONK["hair_hi"], rim_strength=0.16,
    )

    # 5. UNMISTAKABLE Fluffy Pointed Orange Cat/Fox Ears + Spiky Messy Hair Tufts!
    for sx in (-1.0, 1.0):
        e_base = _xform(p, R, sc, sx * 0.145, head_y + 0.18, 0.01)
        e_tip = _xform(p, R, sc, sx * 0.255, head_y + 0.42, 0.03)
        draw_capsule_3d(fb, cam, e_base, e_tip, 0.082 * sc, CHONK["hair"], r1=0.018 * sc, color_b=CHONK["hair_sh"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.18)
        if not fast:
            ei_base = _xform(p, R, sc, sx * 0.155, head_y + 0.20, 0.065)
            ei_tip = _xform(p, R, sc, sx * 0.235, head_y + 0.36, 0.072)
            draw_capsule_3d(fb, cam, ei_base, ei_tip, 0.044 * sc, CHONK["ear_inner"], r1=0.012 * sc,
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
        # Flared spiky ginger cheek/neck tufts
        t0 = _xform(p, R, sc, sx * 0.20, head_y + 0.02, -0.06)
        t1 = _xform(p, R, sc, sx * 0.32 + float(hair_sway) * 0.2, head_y - 0.16, -0.10)
        draw_capsule_3d(fb, cam, t0, t1, 0.072 * sc, CHONK["hair"], r1=0.028 * sc, color_b=CHONK["hair_hi"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.20)


# -----------------------------------------------------------------------------
# 4. Kimi-chan (long flowing platinum silver hair, warm smile, monochrome black/white + sash!)
# -----------------------------------------------------------------------------
def draw_kimi_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    scale: float = 1.0,
    outfit: str = "stage",
    expr: str = "smile",
    arm_l=None,
    arm_r=None,
    head_bob: float = 0.0,
    hair_sway: float = 0.0,
    light_dir=(0.45, 0.78, 0.43),
    point_lights=(),
    t: float = 0.0,
    seated: bool = False,
    lod: int = 1,
) -> None:
    """Draw Kimi-chan: long flowing platinum silver-white hair, warm beaming smile,
    sleek monochrome black & white stage outfit with flowing striped sash ribbon."""
    _rot_matrix, _xform, _resolve_arm_pose, _draw_pleated_skirt_3d = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.34 if seated else 0.0
    _, _, z_mid, ok = cam.project(_xform(p, R, sc, 0.0, 1.08 + y_off, 0.0))
    if not bool(ok) or float(z_mid) > 125.0:
        return

    ldir, pls = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.47 + y_off + float(head_bob)

    # 1. Slender Legs & Monochrome Boots
    if not seated:
        for sx in (-1.0, 1.0):
            hip = _xform(p, R, sc, sx * 0.095, 0.70 + y_off, 0.0)
            ankle = _xform(p, R, sc, sx * 0.10, 0.08 + y_off, 0.01)
            if fast:
                draw_capsule_3d(fb, cam, hip, ankle, 0.056 * sc, KIMI["skin"], r1=0.044 * sc, color_b=KIMI["black"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
            else:
                knee = _xform(p, R, sc, sx * 0.10, 0.37 + y_off, 0.02)
                draw_capsule_3d(fb, cam, hip, knee, 0.060 * sc, KIMI["skin"], r1=0.050 * sc, color_b=KIMI["skin_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
                draw_capsule_3d(fb, cam, knee, ankle, 0.048 * sc, KIMI["skin"], r1=0.040 * sc, color_b=KIMI["skin_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
                draw_ellipsoid_3d(fb, cam, _xform(p, R, sc, sx * 0.10, 0.045 + y_off, 0.065),
                                  (0.054 * sc, 0.042 * sc, 0.090 * sc), KIMI["black"], rot=R,
                                  mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.35)
    else:
        for sx in (-1.0, 1.0):
            draw_capsule_3d(fb, cam, _xform(p, R, sc, sx * 0.10, 0.70 + y_off, 0.02),
                            _xform(p, R, sc, sx * 0.11, 0.66 + y_off, 0.29), 0.056 * sc, KIMI["skin"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 2. Monochrome Black/White Stage Outfit + Flowing Striped Side Sash Ribbon!
    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc, y_bot=0.61 + y_off, y_top=0.97 + y_off, r_bot=0.255, r_top=0.135,
        base_col=KIMI["charcoal"], dark_col=KIMI["black"], stripe_col=KIMI["white"],
        ldir=ldir, point_lights=pls,
    )
    # Flowing black-and-white sash ribbon fluttering off her left hip (matches Kimi ref!)
    sw_s = float(hair_sway) * 0.35 + 0.05 * math.sin(t * 3.2)
    sash_top = _xform(p, R, sc, 0.16, 0.90 + y_off, 0.06)
    sash_bot = _xform(p, R, sc, 0.32 + sw_s, 0.44 + y_off, -0.02)
    draw_capsule_3d(fb, cam, sash_top, sash_bot, 0.048 * sc, KIMI["white"], r1=0.028 * sc, color_b=KIMI["black"],
                    mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.14)
    # Sleek black stage top with crisp white halter piping & white K accent
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 0.96 + y_off, 0.0), _xform(p, R, sc, 0.0, 1.22 + y_off, 0.0),
        0.132 * sc, KIMI["black"], r1=0.148 * sc, color_b=KIMI["charcoal"],
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.18,
    )
    draw_ellipsoid_3d(
        fb, cam, _xform(p, R, sc, 0.08, 1.12 + y_off, 0.145), (0.032 * sc, 0.036 * sc, 0.018 * sc),
        KIMI["white"], rot=R, mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, emissive=0.35,
    )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.22 + y_off, 0.0), _xform(p, R, sc, 0.0, head_y - 0.14, 0.0),
        0.050 * sc, KIMI["skin_sh"], mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.06,
    )

    # 3. Graceful Arms
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose(spec, side, outfit, t, sh_y=1.19, sh_x=0.175)
        sh_w = _xform(p, R, sc, float(sh_l[0]), float(sh_l[1]) + y_off, float(sh_l[2]))
        el_w = _xform(p, R, sc, float(el_l[0]), float(el_l[1]) + y_off, float(el_l[2]))
        hn_w = _xform(p, R, sc, float(hn_l[0]), float(hn_l[1]) + y_off, float(hn_l[2]))
        draw_capsule_3d(fb, cam, sh_w, el_w, 0.044 * sc, KIMI["skin"], r1=0.040 * sc,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
        draw_capsule_3d(fb, cam, el_w, hn_w, 0.040 * sc, KIMI["skin"], r1=0.035 * sc, color_b=KIMI["skin_sh"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
        draw_ellipsoid_3d(fb, cam, hn_w, 0.038 * sc, KIMI["skin"],
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 4. Head + Warm Beaming Smile + Platinum Silver Bangs
    head_c = _xform(p, R, sc, 0.0, head_y, 0.0)
    draw_ellipsoid_3d(
        fb, cam, head_c, (0.250 * sc, 0.242 * sc, 0.240 * sc), KIMI["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.09,
        surface_fn=_make_llm_head_shader(
            KIMI["skin"], KIMI["skin_sh"], KIMI["blush"], KIMI["eye_hi"], KIMI["eye_lo"],
            KIMI["eye_dark"], KIMI["white"], KIMI["mouth"], KIMI["mouth_deep"],
            KIMI["hair"], KIMI["hair_hi"], KIMI["hair_sh"], expr,
            eye_emissive=0.14,
        ),
        rim_color=KIMI["white"], rim_strength=0.18,
    )

    # 5. Long Sweeping Platinum Silver-White Hair Cascade (unmistakably flowing!)
    strands = (
        ((-0.20, -0.09, 0.68, -0.14), (0.0, -0.19, 0.76, 0.04), (0.20, -0.09, 0.68, 0.18))
        if fast
        else (
            (-0.20, -0.08, 0.65, -0.12),
            (-0.10, -0.17, 0.74, -0.03),
            ( 0.00, -0.20, 0.78,  0.06),
            ( 0.10, -0.17, 0.74,  0.14),
            ( 0.20, -0.08, 0.65,  0.22),
        )
    )
    for idx_s, (sx, zr, ly, sweep_x) in enumerate(strands):
        sw = float(hair_sway) + 0.06 * math.sin(t * 2.9 + idx_s * 0.75)
        h0 = _xform(p, R, sc, sx, head_y + 0.05, zr)
        h2 = _xform(p, R, sc, sx * 1.12 + sweep_x + sw * 0.55, head_y - ly, zr - 0.06)
        if fast:
            draw_capsule_3d(fb, cam, h0, h2, 0.096 * sc, KIMI["hair"], r1=0.044 * sc, color_b=KIMI["hair_sh"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.22)
        else:
            h1 = _xform(p, R, sc, sx * 1.08 + sweep_x * 0.45 + sw * 0.25, head_y - ly * 0.48, zr - 0.04)
            c_top = KIMI["hair_hi"] if idx_s in (1, 3) else KIMI["hair"]
            draw_capsule_3d(fb, cam, h0, h1, 0.082 * sc, c_top, r1=0.078 * sc, color_b=KIMI["hair"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.24)
            draw_capsule_3d(fb, cam, h1, h2, 0.076 * sc, KIMI["hair"], r1=0.036 * sc, color_b=KIMI["hair_sh"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.22)


# -----------------------------------------------------------------------------
# 5. Dipsy (twin Chinese buns + blue/white hair flowers & tassels, round glasses, blue/gold qipao!)
# -----------------------------------------------------------------------------
def _make_dipsy_qipao_shader(R: np.ndarray):
    """Royal-blue qipao dress with golden floral blossoms & crisp white ocean-wave hem!"""
    rx, rz = R[:, 0], R[:, 2]

    def surface_fn(hv: np.ndarray, nrm: np.ndarray, col: np.ndarray):
        nx = nrm[:, 0] * rx[0] + nrm[:, 1] * rx[1] + nrm[:, 2] * rx[2]
        nz = nrm[:, 0] * rz[0] + nrm[:, 1] * rz[1] + nrm[:, 2] * rz[2]
        ang = np.arctan2(nx, nz)
        out = np.broadcast_to(DIPSY["blue"].reshape(1, 3), col.shape).copy()
        # Rich royal-blue sheen gradient
        hi = F32(0.5) + F32(0.5) * np.sin(ang * F32(3.0))
        out = out * (F32(0.75) + F32(0.25) * hi[:, None]) + DIPSY["blue_hi"] * (F32(0.25) * hi[:, None])
        # Golden floral brocade spots across torso/skirt
        fl = (np.sin(ang * F32(6.0) + hv * F32(9.0)) * np.cos(ang * F32(4.0) - hv * F32(11.0))) > F32(0.58)
        out[fl] = DIPSY["gold"]
        # Crisp white undulating ocean-wave hem band at bottom!
        wave = F32(0.16) + F32(0.055) * np.sin(ang * F32(6.0))
        is_wave = (hv >= wave - F32(0.06)) & (hv <= wave + F32(0.04))
        out[is_wave] = DIPSY["white"]
        # Gold mandarin collar trim at top
        out[hv > F32(0.90)] = DIPSY["gold"]
        return out

    return surface_fn


def draw_dipsy_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    scale: float = 1.0,
    outfit: str = "stage",
    expr: str = "idle",
    arm_l=None,
    arm_r=None,
    head_bob: float = 0.0,
    hair_sway: float = 0.0,
    light_dir=(0.45, 0.78, 0.43),
    point_lights=(),
    t: float = 0.0,
    seated: bool = False,
    lod: int = 1,
) -> None:
    """Draw Dipsy: dark twin Chinese buns + royal-blue/white hair flowers & gold tassels,
    round wire-frame glasses, royal-blue & gold wave qipao dress."""
    _rot_matrix, _xform, _resolve_arm_pose, _ = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.34 if seated else 0.0
    _, _, z_mid, ok = cam.project(_xform(p, R, sc, 0.0, 1.08 + y_off, 0.0))
    if not bool(ok) or float(z_mid) > 125.0:
        return

    ldir, pls = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.46 + y_off + float(head_bob)
    qipao_fn = _make_dipsy_qipao_shader(R)

    # 1. Legs & Blue/Gold Slippers
    if not seated:
        for sx in (-1.0, 1.0):
            hip = _xform(p, R, sc, sx * 0.095, 0.68 + y_off, 0.0)
            ankle = _xform(p, R, sc, sx * 0.10, 0.08 + y_off, 0.01)
            if fast:
                draw_capsule_3d(fb, cam, hip, ankle, 0.056 * sc, DIPSY["skin"], r1=0.044 * sc, color_b=DIPSY["blue_dark"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
            else:
                knee = _xform(p, R, sc, sx * 0.10, 0.36 + y_off, 0.02)
                draw_capsule_3d(fb, cam, hip, knee, 0.060 * sc, DIPSY["skin"], r1=0.050 * sc, color_b=DIPSY["skin_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
                draw_capsule_3d(fb, cam, knee, ankle, 0.048 * sc, DIPSY["skin"], r1=0.040 * sc, color_b=DIPSY["skin_sh"],
                                mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
                draw_ellipsoid_3d(fb, cam, _xform(p, R, sc, sx * 0.10, 0.045 + y_off, 0.065),
                                  (0.052 * sc, 0.040 * sc, 0.088 * sc), DIPSY["blue_dark"], rot=R,
                                  mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.30)
    else:
        for sx in (-1.0, 1.0):
            draw_capsule_3d(fb, cam, _xform(p, R, sc, sx * 0.10, 0.68 + y_off, 0.02),
                            _xform(p, R, sc, sx * 0.11, 0.64 + y_off, 0.29), 0.056 * sc, DIPSY["skin"],
                            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 2. Exquisite Royal-Blue & Gold Floral/Wave Qipao Dress + Mandarin Collar + Side Tassel!
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 0.66 + y_off, 0.0), _xform(p, R, sc, 0.0, 1.24 + y_off, 0.0),
        0.215 * sc, DIPSY["blue"], r1=0.140 * sc,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.20, surface_fn=qipao_fn,
    )
    # Flowing royal-blue & gold waist tassel on her right hip
    if not fast:
        sw_t = float(hair_sway) * 0.25 + 0.04 * math.sin(t * 3.0)
        draw_capsule_3d(
            fb, cam, _xform(p, R, sc, -0.18, 0.86 + y_off, 0.05),
            _xform(p, R, sc, -0.25 + sw_t, 0.50 + y_off, 0.02),
            0.032 * sc, DIPSY["gold"], r1=0.022 * sc, color_b=DIPSY["blue_hi"],
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.25,
        )
    draw_capsule_3d(
        fb, cam, _xform(p, R, sc, 0.0, 1.23 + y_off, 0.0), _xform(p, R, sc, 0.0, head_y - 0.14, 0.0),
        0.050 * sc, DIPSY["skin_sh"], mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.06,
    )

    # 3. Graceful Arms (sleeveless halter qipao!)
    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose(spec, side, outfit, t, sh_y=1.18, sh_x=0.175)
        sh_w = _xform(p, R, sc, float(sh_l[0]), float(sh_l[1]) + y_off, float(sh_l[2]))
        el_w = _xform(p, R, sc, float(el_l[0]), float(el_l[1]) + y_off, float(el_l[2]))
        hn_w = _xform(p, R, sc, float(hn_l[0]), float(hn_l[1]) + y_off, float(hn_l[2]))
        draw_capsule_3d(fb, cam, sh_w, el_w, 0.044 * sc, DIPSY["skin"], r1=0.040 * sc,
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
        draw_capsule_3d(fb, cam, el_w, hn_w, 0.040 * sc, DIPSY["skin"], r1=0.035 * sc, color_b=DIPSY["skin_sh"],
                        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)
        draw_ellipsoid_3d(fb, cam, hn_w, 0.038 * sc, DIPSY["skin"],
                          mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.08)

    # 4. Head + Iconic Round Wire-Frame Glasses + Dark Espresso Hair
    head_c = _xform(p, R, sc, 0.0, head_y, 0.0)
    draw_ellipsoid_3d(
        fb, cam, head_c, (0.250 * sc, 0.240 * sc, 0.238 * sc), DIPSY["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.09,
        surface_fn=_make_llm_head_shader(
            DIPSY["skin"], DIPSY["skin_sh"], DIPSY["blush"], DIPSY["eye_hi"], DIPSY["eye_lo"],
            DIPSY["eye_dark"], DIPSY["white"], DIPSY["mouth"], DIPSY["mouth_deep"],
            DIPSY["hair"], DIPSY["hair_hi"], DIPSY["hair"], expr,
            glasses_col=DIPSY["glasses"], eye_emissive=0.12,
        ),
        rim_color=DIPSY["blue_hi"], rim_strength=0.14,
    )

    # 5. UNMISTAKABLE Twin Chinese Hair Buns + Royal-Blue/White Flowers & Hanging Gold/Blue Tassels!
    for sx in (-1.0, 1.0):
        # Plump round bun perched high on left & right
        bun_c = _xform(p, R, sc, sx * 0.24, head_y + 0.22, -0.02)
        draw_ellipsoid_3d(
            fb, cam, bun_c, (0.125 * sc, 0.125 * sc, 0.115 * sc), DIPSY["hair"], rot=R,
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, spec=0.22,
        )
        # Bright royal-blue & snowy-white hair flower ornament at bun base
        fl_c = _xform(p, R, sc, sx * 0.23, head_y + 0.16, 0.095)
        draw_ellipsoid_3d(
            fb, cam, fl_c, (0.068 * sc, 0.062 * sc, 0.042 * sc), DIPSY["blue_hi"], rot=R,
            mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, emissive=0.35,
        )
        if not fast:
            draw_ellipsoid_3d(
                fb, cam, _xform(p, R, sc, sx * 0.23, head_y + 0.16, 0.125), 0.032 * sc, DIPSY["white"],
                mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, emissive=0.35,
            )
        # Hanging gold & royal-blue silk tassel swaying below each bun!
        sw_b = float(hair_sway) * 0.3 + 0.035 * math.sin(t * 3.8 + sx)
        ts0 = _xform(p, R, sc, sx * 0.29, head_y + 0.10, 0.02)
        ts1 = _xform(p, R, sc, sx * 0.32 + sw_b, head_y - 0.14, 0.00)
        draw_capsule_3d(fb, cam, ts0, ts1, 0.024 * sc, DIPSY["gold"], r1=0.032 * sc, color_b=DIPSY["blue_hi"],
                        mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, emissive=0.32)


__all__ = [
    "MINI",
    "INKY",
    "CHONK",
    "KIMI",
    "DIPSY",
    "draw_mini_3d",
    "draw_inky_3d",
    "draw_chonk_3d",
    "draw_kimi_3d",
    "draw_dipsy_3d",
]
