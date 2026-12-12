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
    _compile_point_lights,
    draw_capsule_3d,
    draw_capsules_batch,
    draw_ellipsoid_3d,
    draw_ellipsoids_batch,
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


def _pal_tuples(d: dict[str, np.ndarray]) -> dict[str, tuple[float, float, float]]:
    return {k: (float(v[0]), float(v[1]), float(v[2])) for k, v in d.items()}


_MINI_T = _pal_tuples(MINI)
_INKY_T = _pal_tuples(INKY)
_CHONK_T = _pal_tuples(CHONK)
_KIMI_T = _pal_tuples(KIMI)
_DIPSY_T = _pal_tuples(DIPSY)
_CHONK_PAL = np.stack((CHONK["gold"], CHONK["orange"], CHONK["hair"], CHONK["crimson"]), axis=0)


def _prep_lights(light_dir, point_lights):
    return normalize3(light_dir), _compile_point_lights(point_lights)


_CACHED_HELPERS = None


def _helpers():
    global _CACHED_HELPERS
    if _CACHED_HELPERS is None:
        from ._characters import (
            _LocalFrame,
            _add_cap,
            _add_ell,
            _draw_pleated_skirt_3d,
            _resolve_arm_pose_t,
            _rot_matrix,
        )
        _CACHED_HELPERS = (_rot_matrix, _LocalFrame, _add_cap, _add_ell, _resolve_arm_pose_t, _draw_pleated_skirt_3d)
    return _CACHED_HELPERS


# -----------------------------------------------------------------------------
# Generic clean anime head shader supporting split hair, glasses & expressions
# (cached per character + expression, masked hair/face loops for 2-3x speedup!)
# -----------------------------------------------------------------------------
_LLM_HEAD_SHADER_CACHE: dict[tuple, callable] = {}


def _get_llm_head_shader(char_key: str, expr: str):
    ex_k = (expr or "idle").strip().lower()
    ck = (char_key, ex_k)
    fn = _LLM_HEAD_SHADER_CACHE.get(ck)
    if fn is not None:
        return fn
    if len(_LLM_HEAD_SHADER_CACHE) > 96:
        _LLM_HEAD_SHADER_CACHE.clear()
    if char_key == "mini":
        fn = _make_llm_head_shader(
            MINI["skin"], MINI["skin_sh"], MINI["blush"], MINI["eye_hi"], MINI["eye_lo"],
            MINI["eye_dark"], MINI["white"], MINI["mouth"], MINI["mouth_deep"],
            MINI["hair_black"], MINI["hair_black_hi"], MINI["hair_black"], ex_k,
            hair_r=MINI["hair_white"], hair_r_hi=MINI["white"], hair_r_sh=MINI["hair_white_sh"],
            eye_emissive=0.35, cool_lids=True,
        )
    elif char_key == "inky":
        fn = _make_llm_head_shader(
            INKY["skin"], INKY["skin_sh"], INKY["blush"], INKY["eye_hi"], INKY["eye_lo"],
            INKY["eye_dark"], INKY["white"], INKY["mouth"], INKY["mouth_deep"],
            INKY["hair"], INKY["hair_hi"], INKY["ink"], ex_k,
            eye_emissive=0.40,
        )
    elif char_key == "chonk":
        fn = _make_llm_head_shader(
            CHONK["skin"], CHONK["skin_sh"], CHONK["blush"], CHONK["eye_hi"], CHONK["eye_lo"],
            CHONK["eye_dark"], CHONK["white"], CHONK["mouth"], CHONK["mouth_deep"],
            CHONK["hair"], CHONK["hair_hi"], CHONK["hair_sh"], ex_k,
            eye_emissive=0.35,
        )
    elif char_key == "kimi":
        fn = _make_llm_head_shader(
            KIMI["skin"], KIMI["skin_sh"], KIMI["blush"], KIMI["eye_hi"], KIMI["eye_lo"],
            KIMI["eye_dark"], KIMI["white"], KIMI["mouth"], KIMI["mouth_deep"],
            KIMI["hair"], KIMI["hair_hi"], KIMI["hair_sh"], ex_k,
            eye_emissive=0.14,
        )
    else:
        fn = _make_llm_head_shader(
            DIPSY["skin"], DIPSY["skin_sh"], DIPSY["blush"], DIPSY["eye_hi"], DIPSY["eye_lo"],
            DIPSY["eye_dark"], DIPSY["white"], DIPSY["mouth"], DIPSY["mouth_deep"],
            DIPSY["hair"], DIPSY["hair_hi"], DIPSY["hair"], ex_k,
            glasses_col=DIPSY["glasses"], eye_emissive=0.12,
        )
    _LLM_HEAD_SHADER_CACHE[ck] = fn
    return fn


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
    use_lids = cool_lids or ex_k in ("smug", "tease", "focused")
    inv_ew = F32(1.0 / 0.175)
    inv_eh = F32(1.0 / (0.135 if use_lids else 0.165))
    lid_y = F32(0.055) if use_lids else F32(0.11)
    eye_em = eye_hi * F32(eye_emissive) if eye_emissive > 0.0 else None
    spark_em = white * F32(0.45 if ex_k == "awe" else 0.32)
    spark_r2 = F32(0.042 * 0.042)
    spark2_r2 = F32(0.030 * 0.030)
    gr_lo2 = F32(0.185 * 0.185)
    gr_hi2 = F32(0.230 * 0.230)

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)

        chin = ((-ly - F32(0.38)) * F32(1.5)).clip(F32(0.0), F32(0.45))[:, None]
        out[:] = skin + (skin_sh - skin) * chin

        bangs_y = F32(0.16) + F32(0.065) * np.cos(lx * F32(9.2)) - F32(0.05) * (lx * lx)
        side_lock_x = F32(0.66) - F32(0.10) * np.maximum(-ly, F32(0.0))
        is_hair = (
            (lz < F32(0.24))
            | (ly > bangs_y)
            | ((np.abs(lx) > side_lock_x) & (lz < F32(0.75)) & (ly > F32(-0.72)))
        )

        if is_hair.any():
            hi = is_hair.nonzero()[0]
            hlx, hly, hlz = lx[hi], ly[hi], lz[hi]
            strands = F32(0.5) + F32(0.5) * np.sin(np.arctan2(hlx, hlz) * F32(18.0))
            ry_h = (hly - F32(0.38)) * F32(4.5)
            ring = np.exp(-(ry_h * ry_h)) * (F32(0.65) + F32(0.35) * strands)
            low_sh = ((-hly - F32(0.04)) * F32(1.4)).clip(F32(0.0), F32(0.62))[:, None]
            if split_hair:
                is_r = (hlx >= F32(0.0))[:, None]
                hb = np.where(is_r, hair_r, hair_l)
                hhi = np.where(is_r, hair_r_hi, hair_l_hi)
                hsh = np.where(is_r, hair_r_sh, hair_l_sh)
                hc = hb + (hsh - hb) * low_sh
                hc = hc + (hhi - hc) * (ring * F32(0.55))[:, None]
            else:
                hc = hair_l + (hair_l_sh - hair_l) * low_sh
                hc = hc + (hair_l_hi - hc) * (ring * F32(0.58))[:, None]
            out[hi] = hc

        face = (~is_hair) & (lz > F32(0.28))
        if not face.any():
            return out, em

        fi = face.nonzero()[0]
        flx, fly = lx[fi], ly[fi]
        fout = out[fi]
        fem = em[fi]

        # Blush
        by_b = (fly + F32(0.23)) * F32(10.0)
        bxl = (flx + F32(0.42)) * F32(1.0 / 0.16)
        bxr = (flx - F32(0.42)) * F32(1.0 / 0.16)
        bw = (np.exp(-(np.minimum(bxl * bxl, bxr * bxr) + by_b * by_b) * F32(1.45)) * F32(0.56))[:, None]
        fout = fout + (blush - fout) * bw

        # Eyes
        ey = fly + F32(0.05)
        for side_x in (-0.30, 0.30):
            ex = flx - F32(side_x)
            if ex_k == "blink":
                arc = (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(-0.04) + F32(1.7) * ex * ex)) < F32(0.036))
                if arc.any():
                    fout[arc] = eye_dark
            elif ex_k in ("happy", "hype") or (ex_k == "wink" and side_x > 0.0):
                arc = (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(0.05) - F32(2.2) * ex * ex)) < F32(0.040))
                if arc.any():
                    fout[arc] = eye_dark
            else:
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
                        gt = (((i_ey + F32(0.12)) * F32(1.0 / 0.22)).clip(F32(0.0), F32(1.0)) * F32(0.72))[:, None]
                        fout[ii] = eye_hi + (eye_lo - eye_hi) * gt
                        if eye_em is not None:
                            fem[ii] = eye_em
                        px_e = i_ex * F32(20.0)
                        py_e = (i_ey + F32(0.005)) * F32(1.0 / 0.055)
                        pup = (px_e * px_e + py_e * py_e) < F32(1.0)
                        if pup.any():
                            fout[ii[pup]] = eye_dark

                    dx_s = e_ex + F32(0.045)
                    dy_s = e_ey - F32(0.02)
                    spark = (dx_s * dx_s + dy_s * dy_s) < spark_r2
                    if ex_key_awe := (ex_k == "awe"):
                        dx_s2 = e_ex - F32(0.045)
                        dy_s2 = e_ey + F32(0.035)
                        spark = spark | ((dx_s2 * dx_s2 + dy_s2 * dy_s2) < spark2_r2)
                    if spark.any():
                        si = ei_loc[spark]
                        fout[si] = white
                        fem[si] = spark_em

                lash = (np.abs(ex) < F32(0.195)) & (ey >= lid_y - F32(0.024)) & (ey <= lid_y + F32(0.046))
                if lash.any():
                    fout[lash] = eye_dark

        # Mouth
        mx = flx
        my = fly + F32(0.35)
        if ex_k in ("talk", "happy", "hype", "sing", "smile"):
            mxn = mx * F32(1.0 / 0.125)
            myn = my * F32(1.0 / 0.085)
            in_m = (mxn * mxn + myn * myn) < F32(1.0)
            if in_m.any():
                fout[in_m] = mouth_col
                deep = in_m & (my > F32(0.01))
                if deep.any():
                    fout[deep] = mouth_deep
        elif ex_k == "awe":
            mxn = mx * F32(1.0 / 0.068)
            myn = my * F32(1.0 / 0.058)
            in_a = (mxn * mxn + myn * myn) < F32(1.0)
            if in_a.any():
                fout[in_a] = mouth_col
        else:
            mxn = mx * F32(1.0 / 0.12)
            s_curve = F32(0.032) * (mxn * mxn) - F32(0.012)
            m_line = (np.abs(mx) < F32(0.125)) & (np.abs(my - s_curve) < F32(0.025))
            if m_line.any():
                fout[m_line] = mouth_col

        out[fi] = fout
        em[fi] = fem

        # Optional iconic round wire-frame glasses (Dipsy!) — can overlap slightly over bangs
        if glasses_col is not None:
            g_front = lz > F32(0.30)
            if g_front.any():
                gi = g_front.nonzero()[0]
                glx, gly, glz = lx[gi], ly[gi], lz[gi]
                gey = gly + F32(0.05)
                gey2 = gey * gey
                exl = glx + F32(0.30)
                exr = glx - F32(0.30)
                gr2_l = exl * exl + gey2
                gr2_r = exr * exr + gey2
                ring_g = (
                    ((gr2_l >= gr_lo2) & (gr2_l <= gr_hi2))
                    | ((gr2_r >= gr_lo2) & (gr2_r <= gr_hi2))
                    | ((glz > F32(0.35)) & (np.abs(glx) <= F32(0.12)) & (np.abs(gly + F32(0.04)) < F32(0.025)))
                )
                if ring_g.any():
                    out[gi[ring_g]] = glasses_col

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
    _rot_matrix, _LocalFrame, _add_cap, _add_ell, _resolve_arm_pose_t, _draw_pleated_skirt_3d = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.34 if seated else 0.0
    fr = _LocalFrame(p, R, sc)
    mp = fr.pt(0.0, 1.05 + y_off, 0.0)
    _, _, z_mid = cam._pt_to_cam(mp[0], mp[1], mp[2])
    if z_mid <= cam._fnear or z_mid > 125.0:
        return

    ldir, clights = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.44 + y_off + float(head_bob)
    mt = _MINI_T
    caps = []
    ells = []

    if not seated:
        for sx in (-1.0, 1.0):
            hip = fr.pt(sx * 0.095, 0.68 + y_off, 0.0)
            ankle = fr.pt(sx * 0.10, 0.08 + y_off, 0.01)
            if fast:
                _add_cap(caps, hip, ankle, 0.056 * sc, mt["skin"], r1=0.044 * sc, c1=mt["jacket"], spec=0.08)
            else:
                knee = fr.pt(sx * 0.10, 0.36 + y_off, 0.02)
                _add_cap(caps, hip, knee, 0.060 * sc, mt["skin"], r1=0.050 * sc, c1=mt["skin_sh"], spec=0.08)
                _add_cap(caps, knee, ankle, 0.048 * sc, mt["skin"], r1=0.040 * sc, c1=mt["skin_sh"], spec=0.08)
                _add_ell(ells, fr.pt(sx * 0.10, 0.045 + y_off, 0.065), (0.055 * sc, 0.042 * sc, 0.092 * sc), mt["jacket"], rot=R, spec=0.32)
    else:
        for sx in (-1.0, 1.0):
            _add_cap(caps, fr.pt(sx * 0.10, 0.68 + y_off, 0.02), fr.pt(sx * 0.11, 0.64 + y_off, 0.28), 0.056 * sc, mt["skin"], spec=0.08)

    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc, y_bot=0.60 + y_off, y_top=0.96 + y_off, r_bot=0.255, r_top=0.135,
        base_col=MINI["jacket_hi"], dark_col=MINI["jacket"], stripe_col=MINI["teal"],
        ldir=ldir, point_lights=clights,
    )
    _add_cap(caps, fr.pt(0.0, 0.96 + y_off, 0.0), fr.pt(0.0, 1.21 + y_off, 0.0), 0.135 * sc, mt["jacket"], r1=0.155 * sc, c1=mt["jacket_hi"], spec=0.16)
    for sx in (-0.095, 0.095):
        _add_cap(caps, fr.pt(sx, 0.96 + y_off, 0.125), fr.pt(sx * 0.9, 1.19 + y_off, 0.122), 0.024 * sc, mt["teal"], c1=mt["white"], mat_id=MAT_GLOW, emissive=0.35)
    _add_cap(caps, fr.pt(0.0, 1.21 + y_off, 0.0), fr.pt(0.0, head_y - 0.14, 0.0), 0.050 * sc, mt["skin_sh"], spec=0.06)

    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose_t(spec, side, outfit, t, sh_y=1.18, sh_x=0.18)
        sh_w = fr.pt(sh_l[0], sh_l[1] + y_off, sh_l[2])
        el_w = fr.pt(el_l[0], el_l[1] + y_off, el_l[2])
        hn_w = fr.pt(hn_l[0], hn_l[1] + y_off, hn_l[2])
        _add_cap(caps, sh_w, el_w, 0.056 * sc, mt["jacket"], r1=0.054 * sc, c1=mt["white"], spec=0.16)
        _add_cap(caps, el_w, hn_w, 0.052 * sc, mt["jacket_hi"], r1=0.042 * sc, c1=mt["jacket"], spec=0.16)
        _add_ell(ells, hn_w, 0.040 * sc, mt["skin"], spec=0.08)

    bob_strands = (
        (-0.21, -0.04, 0.27, mt["hair_black"], mt["hair_black_hi"]),
        (-0.09, -0.18, 0.29, mt["hair_black"], mt["hair_black_hi"]),
        (0.09, -0.18, 0.29, mt["hair_white"], mt["hair_white_sh"]),
        (0.21, -0.04, 0.27, mt["hair_white"], mt["hair_white_sh"]),
    )
    hsw = float(hair_sway) * 0.4
    for idx_s, (sx, zr, ly, c1, c2) in enumerate(bob_strands):
        sw = hsw + 0.02 * math.sin(t * 3.4 + idx_s)
        _add_cap(caps, fr.pt(sx, head_y + 0.06, zr), fr.pt(sx * 0.96 + sw, head_y - ly, zr - 0.01), 0.088 * sc, c1, r1=0.056 * sc, c1=c2, spec=0.22)

    draw_capsules_batch(fb, cam, caps, light_dir=ldir, point_lights=clights)
    draw_ellipsoids_batch(fb, cam, ells, light_dir=ldir, point_lights=clights)

    draw_ellipsoid_3d(
        fb, cam, fr.pt(0.0, head_y, 0.0), (0.252 * sc, 0.240 * sc, 0.238 * sc), MINI["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights, spec=0.09,
        surface_fn=_get_llm_head_shader("mini", expr),
        rim_color=MINI["teal"], rim_strength=0.14,
    )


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
    _rot_matrix, _LocalFrame, _add_cap, _add_ell, _resolve_arm_pose_t, _draw_pleated_skirt_3d = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.30 if seated else 0.0
    fr = _LocalFrame(p, R, sc)
    mp = fr.pt(0.0, 1.05 + y_off, 0.0)
    _, _, z_mid = cam._pt_to_cam(mp[0], mp[1], mp[2])
    if z_mid <= cam._fnear or z_mid > 125.0:
        return

    ldir, clights = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.45 + y_off + float(head_bob)
    it = _INKY_T
    caps = []
    ells = []

    _add_ell(
        ells, fr.pt(0.0, 0.025, 0.0), (0.28 * sc, 0.032 * sc, 0.25 * sc), it["ink"], rot=R,
        spec=0.90, spec_power=48.0, rim_col=it["violet"], rim_str=0.22,
    )
    for sx in (-1.0, 1.0):
        top_i = fr.pt(sx * 0.09, 0.66 + y_off, 0.0)
        mid_i = fr.pt(sx * 0.035, 0.34 + y_off * 0.5, 0.01)
        bot_i = fr.pt(sx * 0.018, 0.03, 0.0)
        _add_cap(caps, top_i, mid_i, 0.072 * sc, it["ink"], r1=0.044 * sc, c1=it["ink_hi"], spec=0.88, spec_power=44.0)
        _add_cap(caps, mid_i, bot_i, 0.042 * sc, it["ink"], r1=0.022 * sc, spec=0.88, spec_power=44.0)

    n_drips = 2 if fast else 4
    inv_nd = 1.6 / max(n_drips - 1, 1)
    for di in range(n_drips):
        ang = -0.8 + di * inv_nd
        dx = 0.21 * math.sin(ang) * (1.0 if di % 2 == 0 else -1.0)
        dz = 0.14 * math.cos(ang)
        ph = (t * 0.85 + di * 0.29) % 1.0
        drop_y = max(0.05, (0.60 + y_off) - ph * (0.55 + y_off))
        _add_cap(caps, fr.pt(dx, 0.62 + y_off, dz), fr.pt(dx * 0.88, max(0.32, 0.56 + y_off - 0.16 * ph), dz * 0.9), 0.020 * sc, it["ink"], r1=0.014 * sc, spec=0.85)
        _add_ell(ells, fr.pt(dx * 0.82, drop_y, dz * 0.85), (0.022 * sc, 0.032 * sc, 0.022 * sc), it["ink"], spec=0.90, rim_col=it["violet"], rim_str=0.25)

    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc, y_bot=0.58 + y_off, y_top=0.96 + y_off, r_bot=0.275, r_top=0.135,
        base_col=INKY["charcoal"], dark_col=INKY["skirt"], stripe_col=INKY["violet"],
        ldir=ldir, point_lights=clights,
    )
    _add_cap(caps, fr.pt(0.0, 0.96 + y_off, 0.0), fr.pt(0.0, 1.22 + y_off, 0.0), 0.134 * sc, it["top"], r1=0.150 * sc, c1=it["top_sh"], spec=0.12)
    _add_cap(caps, fr.pt(0.0, 1.07 + y_off, 0.145), fr.pt(0.0, 1.24 + y_off, 0.112), 0.018 * sc, it["violet"], mat_id=MAT_GLOW, emissive=0.45)
    _add_cap(caps, fr.pt(0.0, 1.22 + y_off, 0.0), fr.pt(0.0, head_y - 0.14, 0.0), 0.050 * sc, it["skin_sh"], spec=0.06)

    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose_t(spec, side, outfit, t, sh_y=1.18, sh_x=0.175)
        sh_w = fr.pt(sh_l[0], sh_l[1] + y_off, sh_l[2])
        el_w = fr.pt(el_l[0], el_l[1] + y_off, el_l[2])
        hn_w = fr.pt(hn_l[0], hn_l[1] + y_off, hn_l[2])
        _add_cap(caps, sh_w, el_w, 0.052 * sc, it["top"], r1=0.044 * sc, c1=it["skin"], spec=0.10)
        _add_cap(caps, el_w, hn_w, 0.042 * sc, it["skin"], r1=0.036 * sc, c1=it["skin_sh"], spec=0.08)
        _add_ell(ells, hn_w, 0.038 * sc, it["skin"], spec=0.08)

    strands = ((-0.18, -0.09, 0.44), (0.0, -0.19, 0.48), (0.18, -0.09, 0.44)) if fast else (
        (-0.20, -0.08, 0.43), (-0.10, -0.17, 0.47), (0.0, -0.20, 0.49), (0.10, -0.17, 0.47), (0.20, -0.08, 0.43)
    )
    hsw = float(hair_sway) * 0.6
    for idx_s, (sx, zr, ly) in enumerate(strands):
        sw = hsw + 0.03 * math.sin(t * 2.8 + idx_s)
        _add_cap(caps, fr.pt(sx, head_y + 0.05, zr), fr.pt(sx * 1.06 + sw, head_y - ly, zr - 0.02), 0.078 * sc, it["hair"], r1=0.042 * sc, c1=it["hair_hi"], spec=0.35)

    draw_capsules_batch(fb, cam, caps, light_dir=ldir, point_lights=clights)
    draw_ellipsoids_batch(fb, cam, ells, light_dir=ldir, point_lights=clights)

    draw_ellipsoid_3d(
        fb, cam, fr.pt(0.0, head_y, 0.0), (0.250 * sc, 0.240 * sc, 0.238 * sc), INKY["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights, spec=0.14,
        surface_fn=_get_llm_head_shader("inky", expr),
        rim_color=INKY["violet"], rim_strength=0.16,
    )


# -----------------------------------------------------------------------------
# 3. Chonk (fiery orange messy hair + fluffy cat ears, gold bell collar, pixel mosaic!)
# -----------------------------------------------------------------------------
def _make_chonk_mosaic_shader(R: np.ndarray):
    """Energetic orange/gold/crimson pixelated mosaic athletic pattern (matches Chonk ref!)."""
    rx0, rx1, rx2 = F32(R[0, 0]), F32(R[1, 0]), F32(R[2, 0])
    rz0, rz1, rz2 = F32(R[0, 2]), F32(R[1, 2]), F32(R[2, 2])
    red = CHONK["red"]

    def surface_fn(hv: np.ndarray, nrm: np.ndarray, col: np.ndarray):
        nx = nrm[:, 0] * rx0 + nrm[:, 1] * rx1 + nrm[:, 2] * rx2
        nz = nrm[:, 0] * rz0 + nrm[:, 1] * rz1 + nrm[:, 2] * rz2
        u = np.floor((np.arctan2(nx, nz) + F32(math.pi)) * F32(4.2)).astype(np.int32)
        v = np.floor(hv * F32(7.0)).astype(np.int32)
        out = _CHONK_PAL[(u * 73 + v * 137) & 3]
        trim = (hv < F32(0.10)) | (hv > F32(0.92))
        if trim.any():
            out = out.copy()
            out[trim] = red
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
    _rot_matrix, _LocalFrame, _add_cap, _add_ell, _resolve_arm_pose_t, _ = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.34 if seated else 0.0
    fr = _LocalFrame(p, R, sc)
    mp = fr.pt(0.0, 1.05 + y_off, 0.0)
    _, _, z_mid = cam._pt_to_cam(mp[0], mp[1], mp[2])
    if z_mid <= cam._fnear or z_mid > 125.0:
        return

    ldir, clights = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.44 + y_off + float(head_bob)
    mosaic_fn = _make_chonk_mosaic_shader(R)
    ct = _CHONK_T
    caps = []
    ells = []

    if not seated:
        for sx in (-1.0, 1.0):
            hip = fr.pt(sx * 0.105, 0.68 + y_off, 0.0)
            ankle = fr.pt(sx * 0.11, 0.08 + y_off, 0.01)
            if fast:
                _add_cap(caps, hip, ankle, 0.064 * sc, ct["skin"], r1=0.048 * sc, c1=ct["red"], spec=0.08)
            else:
                knee = fr.pt(sx * 0.11, 0.36 + y_off, 0.02)
                _add_cap(caps, hip, knee, 0.068 * sc, ct["skin"], r1=0.056 * sc, c1=ct["skin_sh"], spec=0.08)
                _add_cap(caps, knee, ankle, 0.054 * sc, ct["skin"], r1=0.044 * sc, c1=ct["skin_sh"], spec=0.08)
                _add_ell(ells, fr.pt(sx * 0.11, 0.045 + y_off, 0.065), (0.058 * sc, 0.044 * sc, 0.095 * sc), ct["red"], rot=R, spec=0.25)
    else:
        for sx in (-1.0, 1.0):
            _add_cap(caps, fr.pt(sx * 0.11, 0.68 + y_off, 0.02), fr.pt(sx * 0.14, 0.64 + y_off, 0.30), 0.064 * sc, ct["skin"], spec=0.08)

    # Mosaic textured torso/shorts stay on draw_capsule_3d (need surface_fn)
    draw_capsule_3d(
        fb, cam, fr.pt(0.0, 0.65 + y_off, 0.0), fr.pt(0.0, 0.90 + y_off, 0.0),
        0.205 * sc, CHONK["orange"], r1=0.148 * sc,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights, spec=0.12, surface_fn=mosaic_fn,
    )
    _add_cap(caps, fr.pt(0.0, 0.89 + y_off, 0.0), fr.pt(0.0, 1.02 + y_off, 0.0), 0.125 * sc, ct["skin"], r1=0.130 * sc, spec=0.08)
    draw_capsule_3d(
        fb, cam, fr.pt(0.0, 1.00 + y_off, 0.0), fr.pt(0.0, 1.18 + y_off, 0.0),
        0.142 * sc, CHONK["orange"], r1=0.156 * sc,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights, spec=0.12, surface_fn=mosaic_fn,
    )
    _add_cap(caps, fr.pt(0.0, 1.18 + y_off, 0.0), fr.pt(0.0, head_y - 0.14, 0.0), 0.052 * sc, ct["skin_sh"], spec=0.06)
    _add_ell(ells, fr.pt(0.0, 1.24 + y_off, 0.005), (0.072 * sc, 0.028 * sc, 0.070 * sc), ct["red"], rot=R, spec=0.30)
    _add_ell(ells, fr.pt(0.0, 1.205 + y_off, 0.095), 0.038 * sc, ct["gold"], mat_id=MAT_GLOW, emissive=0.52, spec=0.80)

    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose_t(spec, side, outfit, t, sh_y=1.16, sh_x=0.185)
        sh_w = fr.pt(sh_l[0], sh_l[1] + y_off, sh_l[2])
        el_w = fr.pt(el_l[0], el_l[1] + y_off, el_l[2])
        hn_w = fr.pt(hn_l[0], hn_l[1] + y_off, hn_l[2])
        _add_cap(caps, sh_w, el_w, 0.048 * sc, ct["skin"], r1=0.044 * sc, spec=0.08)
        _add_cap(caps, el_w, hn_w, 0.044 * sc, ct["skin"], r1=0.038 * sc, c1=ct["red"] if side < 0 else ct["skin_sh"], spec=0.08)
        _add_ell(ells, hn_w, 0.042 * sc, ct["skin"], spec=0.08)

    hsw = float(hair_sway) * 0.2
    for sx in (-1.0, 1.0):
        _add_cap(caps, fr.pt(sx * 0.145, head_y + 0.18, 0.01), fr.pt(sx * 0.255, head_y + 0.42, 0.03), 0.082 * sc, ct["hair"], r1=0.018 * sc, c1=ct["hair_sh"], spec=0.18)
        if not fast:
            _add_cap(caps, fr.pt(sx * 0.155, head_y + 0.20, 0.065), fr.pt(sx * 0.235, head_y + 0.36, 0.072), 0.044 * sc, ct["ear_inner"], r1=0.012 * sc, spec=0.08)
        _add_cap(caps, fr.pt(sx * 0.20, head_y + 0.02, -0.06), fr.pt(sx * 0.32 + hsw, head_y - 0.16, -0.10), 0.072 * sc, ct["hair"], r1=0.028 * sc, c1=ct["hair_hi"], spec=0.20)

    draw_capsules_batch(fb, cam, caps, light_dir=ldir, point_lights=clights)
    draw_ellipsoids_batch(fb, cam, ells, light_dir=ldir, point_lights=clights)

    draw_ellipsoid_3d(
        fb, cam, fr.pt(0.0, head_y, 0.0), (0.252 * sc, 0.240 * sc, 0.238 * sc), CHONK["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights, spec=0.09,
        surface_fn=_get_llm_head_shader("chonk", expr),
        rim_color=CHONK["hair_hi"], rim_strength=0.16,
    )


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
    _rot_matrix, _LocalFrame, _add_cap, _add_ell, _resolve_arm_pose_t, _draw_pleated_skirt_3d = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.34 if seated else 0.0
    fr = _LocalFrame(p, R, sc)
    mp = fr.pt(0.0, 1.08 + y_off, 0.0)
    _, _, z_mid = cam._pt_to_cam(mp[0], mp[1], mp[2])
    if z_mid <= cam._fnear or z_mid > 125.0:
        return

    ldir, clights = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.47 + y_off + float(head_bob)
    kt = _KIMI_T
    caps = []
    ells = []

    if not seated:
        for sx in (-1.0, 1.0):
            hip = fr.pt(sx * 0.095, 0.70 + y_off, 0.0)
            ankle = fr.pt(sx * 0.10, 0.08 + y_off, 0.01)
            if fast:
                _add_cap(caps, hip, ankle, 0.056 * sc, kt["skin"], r1=0.044 * sc, c1=kt["black"], spec=0.08)
            else:
                knee = fr.pt(sx * 0.10, 0.37 + y_off, 0.02)
                _add_cap(caps, hip, knee, 0.060 * sc, kt["skin"], r1=0.050 * sc, c1=kt["skin_sh"], spec=0.08)
                _add_cap(caps, knee, ankle, 0.048 * sc, kt["skin"], r1=0.040 * sc, c1=kt["skin_sh"], spec=0.08)
                _add_ell(ells, fr.pt(sx * 0.10, 0.045 + y_off, 0.065), (0.054 * sc, 0.042 * sc, 0.090 * sc), kt["black"], rot=R, spec=0.35)
    else:
        for sx in (-1.0, 1.0):
            _add_cap(caps, fr.pt(sx * 0.10, 0.70 + y_off, 0.02), fr.pt(sx * 0.11, 0.66 + y_off, 0.29), 0.056 * sc, kt["skin"], spec=0.08)

    _draw_pleated_skirt_3d(
        fb, cam, p, R, sc, y_bot=0.61 + y_off, y_top=0.97 + y_off, r_bot=0.255, r_top=0.135,
        base_col=KIMI["charcoal"], dark_col=KIMI["black"], stripe_col=KIMI["white"],
        ldir=ldir, point_lights=clights,
    )
    sw_s = float(hair_sway) * 0.35 + 0.05 * math.sin(t * 3.2)
    _add_cap(caps, fr.pt(0.16, 0.90 + y_off, 0.06), fr.pt(0.32 + sw_s, 0.44 + y_off, -0.02), 0.048 * sc, kt["white"], r1=0.028 * sc, c1=kt["black"], spec=0.14)
    _add_cap(caps, fr.pt(0.0, 0.96 + y_off, 0.0), fr.pt(0.0, 1.22 + y_off, 0.0), 0.132 * sc, kt["black"], r1=0.148 * sc, c1=kt["charcoal"], spec=0.18)
    _add_ell(ells, fr.pt(0.08, 1.12 + y_off, 0.145), (0.032 * sc, 0.036 * sc, 0.018 * sc), kt["white"], rot=R, mat_id=MAT_GLOW, emissive=0.35)
    _add_cap(caps, fr.pt(0.0, 1.22 + y_off, 0.0), fr.pt(0.0, head_y - 0.14, 0.0), 0.050 * sc, kt["skin_sh"], spec=0.06)

    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose_t(spec, side, outfit, t, sh_y=1.19, sh_x=0.175)
        sh_w = fr.pt(sh_l[0], sh_l[1] + y_off, sh_l[2])
        el_w = fr.pt(el_l[0], el_l[1] + y_off, el_l[2])
        hn_w = fr.pt(hn_l[0], hn_l[1] + y_off, hn_l[2])
        _add_cap(caps, sh_w, el_w, 0.044 * sc, kt["skin"], r1=0.040 * sc, spec=0.08)
        _add_cap(caps, el_w, hn_w, 0.040 * sc, kt["skin"], r1=0.035 * sc, c1=kt["skin_sh"], spec=0.08)
        _add_ell(ells, hn_w, 0.038 * sc, kt["skin"], spec=0.08)

    strands = (
        ((-0.20, -0.09, 0.68, -0.14), (0.0, -0.19, 0.76, 0.04), (0.20, -0.09, 0.68, 0.18))
        if fast
        else (
            (-0.20, -0.08, 0.65, -0.12),
            (-0.10, -0.17, 0.74, -0.03),
            (0.00, -0.20, 0.78, 0.06),
            (0.10, -0.17, 0.74, 0.14),
            (0.20, -0.08, 0.65, 0.22),
        )
    )
    hsw = float(hair_sway)
    for idx_s, (sx, zr, ly, sweep_x) in enumerate(strands):
        sw = hsw + 0.06 * math.sin(t * 2.9 + idx_s * 0.75)
        h0 = fr.pt(sx, head_y + 0.05, zr)
        h2 = fr.pt(sx * 1.12 + sweep_x + sw * 0.55, head_y - ly, zr - 0.06)
        if fast:
            _add_cap(caps, h0, h2, 0.096 * sc, kt["hair"], r1=0.044 * sc, c1=kt["hair_sh"], spec=0.22)
        else:
            h1 = fr.pt(sx * 1.08 + sweep_x * 0.45 + sw * 0.25, head_y - ly * 0.48, zr - 0.04)
            c_top = kt["hair_hi"] if idx_s in (1, 3) else kt["hair"]
            _add_cap(caps, h0, h1, 0.082 * sc, c_top, r1=0.078 * sc, c1=kt["hair"], spec=0.24)
            _add_cap(caps, h1, h2, 0.076 * sc, kt["hair"], r1=0.036 * sc, c1=kt["hair_sh"], spec=0.22)

    draw_capsules_batch(fb, cam, caps, light_dir=ldir, point_lights=clights)
    draw_ellipsoids_batch(fb, cam, ells, light_dir=ldir, point_lights=clights)

    draw_ellipsoid_3d(
        fb, cam, fr.pt(0.0, head_y, 0.0), (0.250 * sc, 0.242 * sc, 0.240 * sc), KIMI["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights, spec=0.09,
        surface_fn=_get_llm_head_shader("kimi", expr),
        rim_color=KIMI["white"], rim_strength=0.18,
    )


# -----------------------------------------------------------------------------
# 5. Dipsy (twin Chinese buns + blue/white hair flowers & tassels, round glasses, blue/gold qipao!)
# -----------------------------------------------------------------------------
def _make_dipsy_qipao_shader(R: np.ndarray):
    """Royal-blue qipao dress with golden floral blossoms & crisp white ocean-wave hem!"""
    rx0, rx1, rx2 = F32(R[0, 0]), F32(R[1, 0]), F32(R[2, 0])
    rz0, rz1, rz2 = F32(R[0, 2]), F32(R[1, 2]), F32(R[2, 2])
    blue = DIPSY["blue"]
    blue_hi = DIPSY["blue_hi"]
    gold = DIPSY["gold"]
    white = DIPSY["white"]

    def surface_fn(hv: np.ndarray, nrm: np.ndarray, col: np.ndarray):
        nx = nrm[:, 0] * rx0 + nrm[:, 1] * rx1 + nrm[:, 2] * rx2
        nz = nrm[:, 0] * rz0 + nrm[:, 1] * rz1 + nrm[:, 2] * rz2
        ang = np.arctan2(nx, nz)
        hi = (F32(0.125) + F32(0.125) * np.sin(ang * F32(3.0)))[:, None]
        out = blue * (F32(1.0) - hi) + blue_hi * hi
        fl = (np.sin(ang * F32(6.0) + hv * F32(9.0)) * np.cos(ang * F32(4.0) - hv * F32(11.0))) > F32(0.58)
        if fl.any():
            out[fl] = gold
        wave = F32(0.16) + F32(0.055) * np.sin(ang * F32(6.0))
        is_wave = (hv >= wave - F32(0.06)) & (hv <= wave + F32(0.04))
        if is_wave.any():
            out[is_wave] = white
        collar = hv > F32(0.90)
        if collar.any():
            out[collar] = gold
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
    _rot_matrix, _LocalFrame, _add_cap, _add_ell, _resolve_arm_pose_t, _ = _helpers()
    p = v3(pos)
    sc = max(float(scale), 0.05)
    R = _rot_matrix(yaw, pitch, roll)
    y_off = -0.34 if seated else 0.0
    fr = _LocalFrame(p, R, sc)
    mp = fr.pt(0.0, 1.08 + y_off, 0.0)
    _, _, z_mid = cam._pt_to_cam(mp[0], mp[1], mp[2])
    if z_mid <= cam._fnear or z_mid > 125.0:
        return

    ldir, clights = _prep_lights(light_dir, point_lights)
    fast = int(lod) <= 0
    head_y = 1.46 + y_off + float(head_bob)
    qipao_fn = _make_dipsy_qipao_shader(R)
    dt = _DIPSY_T
    caps = []
    ells = []

    if not seated:
        for sx in (-1.0, 1.0):
            hip = fr.pt(sx * 0.095, 0.68 + y_off, 0.0)
            ankle = fr.pt(sx * 0.10, 0.08 + y_off, 0.01)
            if fast:
                _add_cap(caps, hip, ankle, 0.056 * sc, dt["skin"], r1=0.044 * sc, c1=dt["blue_dark"], spec=0.08)
            else:
                knee = fr.pt(sx * 0.10, 0.36 + y_off, 0.02)
                _add_cap(caps, hip, knee, 0.060 * sc, dt["skin"], r1=0.050 * sc, c1=dt["skin_sh"], spec=0.08)
                _add_cap(caps, knee, ankle, 0.048 * sc, dt["skin"], r1=0.040 * sc, c1=dt["skin_sh"], spec=0.08)
                _add_ell(ells, fr.pt(sx * 0.10, 0.045 + y_off, 0.065), (0.052 * sc, 0.040 * sc, 0.088 * sc), dt["blue_dark"], rot=R, spec=0.30)
    else:
        for sx in (-1.0, 1.0):
            _add_cap(caps, fr.pt(sx * 0.10, 0.68 + y_off, 0.02), fr.pt(sx * 0.11, 0.64 + y_off, 0.29), 0.056 * sc, dt["skin"], spec=0.08)

    # Textured qipao dress (surface_fn)
    draw_capsule_3d(
        fb, cam, fr.pt(0.0, 0.66 + y_off, 0.0), fr.pt(0.0, 1.24 + y_off, 0.0),
        0.215 * sc, DIPSY["blue"], r1=0.140 * sc,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights, spec=0.20, surface_fn=qipao_fn,
    )
    if not fast:
        sw_t = float(hair_sway) * 0.25 + 0.04 * math.sin(t * 3.0)
        _add_cap(caps, fr.pt(-0.18, 0.86 + y_off, 0.05), fr.pt(-0.25 + sw_t, 0.50 + y_off, 0.02), 0.032 * sc, dt["gold"], r1=0.022 * sc, c1=dt["blue_hi"], spec=0.25)
    _add_cap(caps, fr.pt(0.0, 1.23 + y_off, 0.0), fr.pt(0.0, head_y - 0.14, 0.0), 0.050 * sc, dt["skin_sh"], spec=0.06)

    for side, spec in ((-1, arm_l), (1, arm_r)):
        sh_l, el_l, hn_l, _ = _resolve_arm_pose_t(spec, side, outfit, t, sh_y=1.18, sh_x=0.175)
        sh_w = fr.pt(sh_l[0], sh_l[1] + y_off, sh_l[2])
        el_w = fr.pt(el_l[0], el_l[1] + y_off, el_l[2])
        hn_w = fr.pt(hn_l[0], hn_l[1] + y_off, hn_l[2])
        _add_cap(caps, sh_w, el_w, 0.044 * sc, dt["skin"], r1=0.040 * sc, spec=0.08)
        _add_cap(caps, el_w, hn_w, 0.040 * sc, dt["skin"], r1=0.035 * sc, c1=dt["skin_sh"], spec=0.08)
        _add_ell(ells, hn_w, 0.038 * sc, dt["skin"], spec=0.08)

    hsw = float(hair_sway) * 0.3
    for sx in (-1.0, 1.0):
        _add_ell(ells, fr.pt(sx * 0.24, head_y + 0.22, -0.02), (0.125 * sc, 0.125 * sc, 0.115 * sc), dt["hair"], rot=R, spec=0.22)
        _add_ell(ells, fr.pt(sx * 0.23, head_y + 0.16, 0.095), (0.068 * sc, 0.062 * sc, 0.042 * sc), dt["blue_hi"], rot=R, mat_id=MAT_GLOW, emissive=0.35)
        if not fast:
            _add_ell(ells, fr.pt(sx * 0.23, head_y + 0.16, 0.125), 0.032 * sc, dt["white"], mat_id=MAT_GLOW, emissive=0.35)
        sw_b = hsw + 0.035 * math.sin(t * 3.8 + sx)
        _add_cap(caps, fr.pt(sx * 0.29, head_y + 0.10, 0.02), fr.pt(sx * 0.32 + sw_b, head_y - 0.14, 0.00), 0.024 * sc, dt["gold"], r1=0.032 * sc, c1=dt["blue_hi"], mat_id=MAT_GLOW, emissive=0.32)

    draw_capsules_batch(fb, cam, caps, light_dir=ldir, point_lights=clights)
    draw_ellipsoids_batch(fb, cam, ells, light_dir=ldir, point_lights=clights)

    draw_ellipsoid_3d(
        fb, cam, fr.pt(0.0, head_y, 0.0), (0.250 * sc, 0.240 * sc, 0.238 * sc), DIPSY["skin"], rot=R,
        mat_id=MAT_CHAR, light_dir=ldir, point_lights=clights, spec=0.09,
        surface_fn=_get_llm_head_shader("dipsy", expr),
        rim_color=DIPSY["blue_hi"], rim_strength=0.14,
    )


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
