# SPDX-License-Identifier: AGPL-3.0-or-later
"""3D Pac-Man-ified chibi girls, bakery sweets, cakes & glowing 3D hearts for Chibi Pac-Party.

Every Pac-girl is rendered as a plump, glossy, bouncy 3D Pac-orb featuring a real
analytic CSG wedge-chomp mouth (opening and snapping shut to the beat & while eating),
expressive anime eyes (`smug`, `sparkle`, `happy`, `hug`, `blink`), rosy blushes,
stubby animated hug-arms, and each girl's unmistakable custom 3D hair & accessories:
  - Pac-Gemma: sky-cyan wavy hair, tilted navy beret + white-rimmed 4-color `G` pin, navy bow
  - Pac-Neon: midnight-indigo hair, glowing electric-cyan & hot-magenta hair ribbons
  - Pac-Mini: crisp 50/50 split jet-black / snowy-white bob, emerald-green eyes, teal accent
  - Pac-Dipsy: dark twin Chinese buns, royal-blue & white hair flowers, gold tassels, round glasses
  - Pac-Kimi: flowing platinum silver-white hair trailing in motion, monochrome black/white K-bow
  - Pac-Chonk: fiery ginger-orange messy tufts, fluffy cat ears, golden-amber eyes, red collar + gold bell, mosaic orb
  - Pac-Inky: glossy jet-black hair, luminous amethyst eyes, lavender-grey body + dripping black-ink wisps
"""

from __future__ import annotations

import math
import numpy as np

from . import _characters as _ch
from ._gfx3d import (
    F32,
    U8,
    MAT_CHAR,
    MAT_FLAME,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_SNOW,
    Camera3D,
    FrameBuffer3D,
    _parse_point_lights,
    _shade_points_and_dir,
    draw_capsule_3d,
    draw_ellipsoid_3d,
    hex_rgb,
    normalize3,
    v3,
)

# -----------------------------------------------------------------------------
# Character palettes (syncing automatically with `_characters.py` when present)
# -----------------------------------------------------------------------------
_FALLBACK_MINI = {
    "accent": hex_rgb("#26d9cf"),
    "hair_l": hex_rgb("#141822"),
    "hair_l_hi": hex_rgb("#3c445c"),
    "hair_r": hex_rgb("#f4f7ff"),
    "hair_r_sh": hex_rgb("#c4d0e6"),
    "skin": hex_rgb("#fff3ec"),
    "skin_sh": hex_rgb("#ebd0c4"),
    "blush": hex_rgb("#ffa5ba"),
    "eye_hi": hex_rgb("#48e672"),
    "eye_lo": hex_rgb("#178c44"),
    "eye_dark": hex_rgb("#121a20"),
    "white": hex_rgb("#ffffff"),
    "black": hex_rgb("#161a24"),
    "teal": hex_rgb("#26d9cf"),
}

_FALLBACK_INKY = {
    "accent": hex_rgb("#9b59ff"),
    "hair": hex_rgb("#12131c"),
    "hair_hi": hex_rgb("#4b466a"),
    "ink": hex_rgb("#0d0d14"),
    "ink_hi": hex_rgb("#3e3a58"),
    "body": hex_rgb("#c8cadc"),
    "body_sh": hex_rgb("#9496b2"),
    "violet": hex_rgb("#9b59ff"),
    "skin": hex_rgb("#fff2ee"),
    "skin_sh": hex_rgb("#e9cdd0"),
    "blush": hex_rgb("#ffa4c8"),
    "eye_hi": hex_rgb("#b478ff"),
    "eye_lo": hex_rgb("#5e24b8"),
    "eye_dark": hex_rgb("#141026"),
    "white": hex_rgb("#ffffff"),
}

_FALLBACK_CHONK = {
    "accent": hex_rgb("#f47a20"),
    "hair": hex_rgb("#f4761e"),
    "hair_hi": hex_rgb("#ffb852"),
    "hair_sh": hex_rgb("#b53c12"),
    "ear_in": hex_rgb("#ffe7cf"),
    "mosaic_a": hex_rgb("#ff9d28"),
    "mosaic_b": hex_rgb("#ffcb38"),
    "mosaic_c": hex_rgb("#dd3828"),
    "collar": hex_rgb("#dc242a"),
    "bell": hex_rgb("#ffe04c"),
    "skin": hex_rgb("#fff2e8"),
    "skin_sh": hex_rgb("#ecc8b6"),
    "blush": hex_rgb("#ff9aa6"),
    "eye_hi": hex_rgb("#ffcb3c"),
    "eye_lo": hex_rgb("#b86610"),
    "eye_dark": hex_rgb("#26160e"),
    "white": hex_rgb("#ffffff"),
}

_FALLBACK_KIMI = {
    "accent": hex_rgb("#e8edf8"),
    "hair": hex_rgb("#dce2f0"),
    "hair_hi": hex_rgb("#ffffff"),
    "hair_sh": hex_rgb("#9aa4bc"),
    "black": hex_rgb("#161822"),
    "pearl": hex_rgb("#f4f6fc"),
    "skin": hex_rgb("#fff4ee"),
    "skin_sh": hex_rgb("#ebd0c6"),
    "blush": hex_rgb("#ffa6b8"),
    "eye_hi": hex_rgb("#d69a68"),
    "eye_lo": hex_rgb("#5c3a2a"),
    "eye_dark": hex_rgb("#1c1518"),
    "white": hex_rgb("#ffffff"),
}

_FALLBACK_DIPSY = {
    "accent": hex_rgb("#2460e8"),
    "hair": hex_rgb("#1e1a22"),
    "hair_hi": hex_rgb("#484256"),
    "blue": hex_rgb("#1e52d8"),
    "blue_hi": hex_rgb("#5c98ff"),
    "blue_dark": hex_rgb("#12308a"),
    "gold": hex_rgb("#f8cb46"),
    "flower_w": hex_rgb("#f8fbff"),
    "glasses": hex_rgb("#2e2624"),
    "skin": hex_rgb("#fff3ec"),
    "skin_sh": hex_rgb("#edd0c2"),
    "blush": hex_rgb("#ffa2b4"),
    "eye_hi": hex_rgb("#8c6244"),
    "eye_lo": hex_rgb("#3e2416"),
    "eye_dark": hex_rgb("#1a1210"),
    "white": hex_rgb("#ffffff"),
}


def get_girl_accent(name: str) -> np.ndarray:
    """Return signature UI/particle accent RGB for a Pac-girl."""
    key = name.lower()
    if key == "gemma":
        return _ch.GEMMA["accent"]
    if key == "neon":
        return _ch.NEON["accent"]
    pal = getattr(_ch, key.upper(), None)
    if isinstance(pal, dict) and "accent" in pal:
        return v3(pal["accent"])
    fb = {
        "mini": _FALLBACK_MINI,
        "inky": _FALLBACK_INKY,
        "chonk": _FALLBACK_CHONK,
        "kimi": _FALLBACK_KIMI,
        "dipsy": _FALLBACK_DIPSY,
    }.get(key, _FALLBACK_MINI)
    return fb["accent"]


def _pal_color(pal_name: str, fallback_dict: dict, *keys: str) -> np.ndarray:
    ext = getattr(_ch, pal_name, None)
    if isinstance(ext, dict):
        for k in keys:
            if k in ext:
                return v3(ext[k])
    for k in keys:
        if k in fallback_dict:
            return fallback_dict[k]
    return fallback_dict["accent"]


def rot_ypr(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Right-handed rotation matrix (local +X viewer-right, +Y up, +Z forward)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], F32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], F32)
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], F32)
    return (Ry @ Rx @ Rz).astype(F32)


def _xform(pos: np.ndarray, R: np.ndarray, scale: float, lx: float, ly: float, lz: float) -> np.ndarray:
    return pos + F32(scale) * (R @ np.array([lx, ly, lz], F32))


# -----------------------------------------------------------------------------
# Analytic 3D Chomping Pac-Orb Primitive (Exact CSG Sphere \ Pac-Man Wedge!)
# -----------------------------------------------------------------------------
_MOUTH_INNER = hex_rgb("#b82c4e")
_MOUTH_DEEP = hex_rgb("#6e142c")
_TONGUE_PINK = hex_rgb("#ff7aa2")
_LIP_TINT = hex_rgb("#ff98b2")


def draw_pac_orb_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    center,
    radii,
    rot: np.ndarray,
    mouth_open: float,
    surface_fn,
    light_dir=(0.38, 0.80, 0.46),
    light_col=(1.0, 0.96, 0.92),
    amb_sky=(0.34, 0.36, 0.46),
    amb_gnd=(0.18, 0.14, 0.20),
    point_lights=(),
    spec: float = 0.24,
    spec_power: float = 28.0,
    rim_color=None,
    rim_strength: float = 0.22,
    mat_id: int = MAT_CHAR,
) -> bool:
    """Analytic ray-traced 3D plump Pac-Man orb with a real carved wedge-chomp mouth!

    In unit-sphere local space:
      - `+Z` is forward (face & Pac-Man chomping wedge)
      - `+Y` is up (anime eyes & bangs sit above the mouth wedge)
      - `+X` is character-left / viewer-right when facing camera (`yaw = 0`)
    """
    cen = v3(center)
    rad = np.full(3, float(radii), F32) if np.ndim(radii) == 0 else v3(radii)
    rad = np.maximum(rad, F32(1e-4))
    rmax = float(np.max(rad))

    xc, yc, zc = cam.world_to_cam(cen)
    zcf = float(zc)
    if zcf + rmax <= cam.near:
        return False

    W, H = fb.W, fb.H
    z_safe = max(zcf - rmax, cam.near * 0.5)
    rp = rmax * float(cam.f) / z_safe + 1.5
    sx = float(cam.cx) + float(cam.f) * float(xc) / max(zcf, cam.near)
    sy = float(cam.cy) - float(cam.f) * float(yc) / max(zcf, cam.near)
    x0 = max(0, int(math.floor(sx - rp)))
    x1 = min(W - 1, int(math.ceil(sx + rp)))
    y0 = max(0, int(math.floor(sy - rp)))
    y1 = min(H - 1, int(math.ceil(sy + rp)))
    if x1 < x0 or y1 < y0:
        return False

    ux, uy, uz = cam.unnorm_rays()
    dx = ux[y0 : y1 + 1, x0 : x1 + 1]
    dy = uy[y0 : y1 + 1, x0 : x1 + 1]
    dz = uz[y0 : y1 + 1, x0 : x1 + 1]

    R = np.asarray(rot, F32)
    oc = cam.pos - cen
    ox = float(oc[0] * R[0, 0] + oc[1] * R[1, 0] + oc[2] * R[2, 0])
    oy = float(oc[0] * R[0, 1] + oc[1] * R[1, 1] + oc[2] * R[2, 1])
    oz = float(oc[0] * R[0, 2] + oc[1] * R[1, 2] + oc[2] * R[2, 2])
    rdx = dx * R[0, 0] + dy * R[1, 0] + dz * R[2, 0]
    rdy = dx * R[0, 1] + dy * R[1, 1] + dz * R[2, 1]
    rdz = dx * R[0, 2] + dy * R[1, 2] + dz * R[2, 2]

    irx, iry, irz = F32(1.0) / rad[0], F32(1.0) / rad[1], F32(1.0) / rad[2]
    sox, soy, soz = F32(ox) * irx, F32(oy) * iry, F32(oz) * irz
    sdx, sdy, sdz = rdx * irx, rdy * iry, rdz * irz

    a = sdx * sdx + sdy * sdy + sdz * sdz
    b = sox * sdx + soy * sdy + soz * sdz
    c = sox * sox + soy * soy + soz * soz - F32(1.0)
    disc = b * b - a * c
    hit = disc >= F32(0.0)
    if not hit.any():
        return False

    inv_a = F32(1.0) / np.maximum(a, F32(1e-7))
    sdisc = np.sqrt(np.maximum(disc, F32(0.0)))
    t_near = (-b - sdisc) * inv_a
    t_far = (-b + sdisc) * inv_a

    # Default: outer sphere surface hit
    t_hit = t_near.copy()
    kind = np.where(hit & (t_near > F32(cam.near)), U8(1), U8(0))  # 0=miss, 1=outer, 2=upper_jaw, 3=lower_jaw

    # Real 3D CSG Pac-Man wedge carving (curved cheek hinge for adorable plump cheeks + crisp V-profile!)
    ha = float(max(0.0, min(0.42, mouth_open)))
    if ha > 0.045:
        y_h = F32(-0.22)
        ch = F32(math.cos(ha))
        sh = F32(math.sin(ha))

        lx_n = sox + t_near * sdx
        ly_n = soy + t_near * sdy
        lz_n = soz + t_near * sdz
        # Hinge curves gracefully forward at outer cheeks so front view has cute cheeks & 3/4 view has true Pac-V!
        z_h_n = F32(-0.02) + F32(0.42) * (lx_n * lx_n)
        sup_n = (ly_n - y_h) * ch - (lz_n - z_h_n) * sh
        slo_n = -(ly_n - y_h) * ch - (lz_n - z_h_n) * sh
        in_wedge = (kind == U8(1)) & (sup_n < F32(0.0)) & (slo_n < F32(0.0))

        if in_wedge.any():
            # Intersect ray with upper & lower jaw planes using local cheek-tapered hinge z_h_n
            sup_o = (soy - y_h) * ch - (soz - z_h_n) * sh
            slo_o = -(soy - y_h) * ch - (soz - z_h_n) * sh
            dup = sdy * ch - sdz * sh
            dlo = -sdy * ch - sdz * sh

            t_up = np.where(dup > F32(1e-5), -sup_o / np.where(dup > F32(1e-5), dup, F32(1.0)), F32(1e9))
            t_lo = np.where(dlo > F32(1e-5), -slo_o / np.where(dlo > F32(1e-5), dlo, F32(1.0)), F32(1e9))

            # Verify plane hit lies within sphere segment and on the front half of the wedge
            ly_u = soy + t_up * sdy
            lz_u = soz + t_up * sdz
            ok_up = (
                in_wedge
                & (t_up > t_near)
                & (t_up < t_far)
                & (t_up > F32(cam.near))
                & (-(ly_u - y_h) * ch - (lz_u - z_h_n) * sh <= F32(0.015))
            )

            ly_l = soy + t_lo * sdy
            lz_l = soz + t_lo * sdz
            ok_lo = (
                in_wedge
                & (t_lo > t_near)
                & (t_lo < t_far)
                & (t_lo > F32(cam.near))
                & ((ly_l - y_h) * ch - (lz_l - z_h_n) * sh <= F32(0.015))
            )

            t_u_eff = np.where(ok_up, t_up, F32(1e9))
            t_l_eff = np.where(ok_lo, t_lo, F32(1e9))
            pick_up = ok_up & (t_u_eff <= t_l_eff)
            pick_lo = ok_lo & (t_l_eff < t_u_eff)
            carved_through = in_wedge & (~pick_up) & (~pick_lo)

            t_hit = np.where(pick_up, t_up, np.where(pick_lo, t_lo, t_hit))
            kind = np.where(pick_up, U8(2), np.where(pick_lo, U8(3), np.where(carved_through, U8(0), kind)))

    z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]
    vis = (kind > U8(0)) & (t_hit > F32(cam.near)) & (t_hit < z_sub)
    if not vis.any():
        return False

    vy, vx = np.nonzero(vis)
    tv = t_hit[vy, vx]
    kv = kind[vy, vx]

    lx = sox + tv * sdx[vy, vx]
    ly = soy + tv * sdy[vy, vx]
    lz = soz + tv * sdz[vy, vx]

    # Local normals: ellipsoid normal for outer skin, jaw-plane normal for mouth interior
    nlx = lx * irx
    nly = ly * iry
    nlz = lz * irz
    if ha > 0.045:
        ch_f = F32(math.cos(ha))
        sh_f = F32(math.sin(ha))
        is_up = kv == U8(2)
        is_lo = kv == U8(3)
        if is_up.any():
            nlx = np.where(is_up, F32(0.0), nlx)
            nly = np.where(is_up, -ch_f * iry, nly)
            nlz = np.where(is_up, sh_f * irz, nlz)
        if is_lo.any():
            nlx = np.where(is_lo, F32(0.0), nlx)
            nly = np.where(is_lo, ch_f * iry, nly)
            nlz = np.where(is_lo, sh_f * irz, nlz)

    nlen = np.maximum(np.sqrt(nlx * nlx + nly * nly + nlz * nlz), F32(1e-6))
    nlx, nly, nlz = nlx / nlen, nly / nlen, nlz / nlen
    nwx = nlx * R[0, 0] + nly * R[0, 1] + nlz * R[0, 2]
    nwy = nlx * R[1, 0] + nly * R[1, 1] + nlz * R[1, 2]
    nwz = nlx * R[2, 0] + nly * R[2, 1] + nlz * R[2, 2]
    nrm = np.stack((nwx, nwy, nwz), axis=-1)

    pts = np.stack(
        (cam.pos[0] + tv * dx[vy, vx], cam.pos[1] + tv * dy[vy, vx], cam.pos[2] + tv * dz[vy, vx]),
        axis=-1,
    )

    n_pix = len(tv)
    base_col = np.empty((n_pix, 3), F32)
    em_arr = np.zeros((n_pix, 3), F32)

    is_outer = kv == U8(1)
    if is_outer.any():
        o_col, o_em = surface_fn(lx[is_outer], ly[is_outer], lz[is_outer])
        base_col[is_outer] = o_col
        if o_em is not None:
            em_arr[is_outer] = o_em

    is_mouth = ~is_outer
    if is_mouth.any():
        mx = lx[is_mouth]
        mz = lz[is_mouth]
        mk = kv[is_mouth]
        # Warm rosy cavity shading deeper toward the hinge + cute pink tongue on lower jaw!
        depth_t = np.clip((mz - F32(0.02)) * F32(1.15), F32(0.0), F32(1.0))
        mc = _MOUTH_DEEP * (F32(1.0) - depth_t[:, None]) + _MOUTH_INNER * depth_t[:, None]
        is_lo_m = mk == U8(3)
        tongue = is_lo_m & (((mx / F32(0.44)) ** 2 + ((mz - F32(0.56)) / F32(0.32)) ** 2) < F32(1.0))
        if tongue.any():
            mc[tongue] = _TONGUE_PINK
        # Soft rosy lip bevel right near sphere boundary
        r_m = np.sqrt(mx * mx + ly[is_mouth] ** 2 + mz * mz)
        lip = r_m > F32(0.90)
        if lip.any():
            mc[lip] = mc[lip] * F32(0.55) + _LIP_TINT * F32(0.45)
        base_col[is_mouth] = mc
        em_arr[is_mouth] = mc * F32(0.18)

    lit = _shade_points_and_dir(
        pts,
        nrm,
        base_col,
        cam.pos,
        normalize3(light_dir),
        v3(light_col),
        v3(amb_sky),
        v3(amb_gnd),
        _parse_point_lights(point_lights),
        spec,
        spec_power,
        em_arr,
    )

    if rim_strength > 0.0:
        vd = normalize3(cam.pos - pts)
        ndv = np.clip(np.sum(nrm * vd, axis=-1, keepdims=True), F32(0.0), F32(1.0))
        rim = np.power(F32(1.0) - ndv, F32(2.3)) * F32(rim_strength) * is_outer[:, None].astype(F32)
        rc = v3(rim_color) if rim_color is not None else v3(amb_sky) * F32(1.9)
        lit = lit + rc * rim

    gy, gx = vy + y0, vx + x0
    fb.rgb[gy, gx] = lit
    fb.zbuf[gy, gx] = tv
    fb.matbuf[gy, gx] = U8(mat_id)
    return True


# -----------------------------------------------------------------------------
# Shared Chibi Pac-Face Painter (Big Expressive Anime Eyes + Blushes + Hair)
# -----------------------------------------------------------------------------
def _paint_pac_face(
    lx: np.ndarray,
    ly: np.ndarray,
    lz: np.ndarray,
    out: np.ndarray,
    em: np.ndarray,
    face_mask: np.ndarray,
    *,
    eye_hi: np.ndarray,
    eye_lo: np.ndarray,
    eye_dark: np.ndarray,
    blush_col: np.ndarray,
    white: np.ndarray,
    expr: str = "idle",
    smug_default: bool = False,
    eye_glow: float = 0.24,
    glasses_col: np.ndarray | None = None,
    mouth_closed_smile: bool = False,
) -> None:
    """Paint expressive anime eyes, rosy blushes, optional glasses & closed smile onto Pac-orb face."""
    if not face_mask.any():
        return
    ex_k = (expr or "idle").lower()

    # Rosy cheek blushes sitting cutely beneath outer eyes
    blush_gain = F32(0.86) if ex_k in ("hug", "happy", "hype") else F32(0.62)
    b_l = ((lx + F32(0.46)) / F32(0.18)) ** 2 + ((ly - F32(0.06)) / F32(0.10)) ** 2
    b_r = ((lx - F32(0.46)) / F32(0.18)) ** 2 + ((ly - F32(0.06)) / F32(0.10)) ** 2
    bw = np.exp(-np.minimum(b_l, b_r) * F32(1.45)) * blush_gain * face_mask
    out[:] = out * (F32(1.0) - bw[:, None]) + blush_col * bw[:, None]
    if ex_k in ("hug", "happy"):
        em[:] = em + blush_col * (bw[:, None] * F32(0.22))

    # Big glossy chibi anime eyes at (lx = ±0.29, ly = +0.26)
    is_smug = (ex_k == "smug") or (smug_default and ex_k == "idle")
    for sx in (-0.29, 0.29):
        ex = lx - F32(sx)
        ey = ly - F32(0.26)

        if ex_k == "blink":
            arc = face_mask & (np.abs(ex) < F32(0.17)) & (np.abs(ey - (F32(-0.02) + F32(1.8) * ex * ex)) < F32(0.042))
            out[arc] = eye_dark
            continue
        if ex_k in ("happy", "hug", "hype") or (ex_k == "wink" and sx > 0.0):
            # Adorable joyful ^ ^ curved anime eyes!
            arc = face_mask & (np.abs(ex) < F32(0.175)) & (np.abs(ey - (F32(0.055) - F32(2.4) * ex * ex)) < F32(0.048))
            out[arc] = eye_dark
            continue

        ew = F32(0.195)
        eh = F32(0.145) if is_smug else F32(0.175)
        lid_y = F32(0.055) if is_smug else F32(0.118)

        r2_e = (ex / ew) ** 2 + (ey / eh) ** 2
        in_eye = face_mask & (r2_e < F32(1.06)) & (ey < lid_y)
        if in_eye.any():
            out[in_eye] = white
            ir2 = (ex / F32(0.132)) ** 2 + ((ey + F32(0.01)) / F32(0.138)) ** 2
            iris = in_eye & (ir2 < F32(1.0))
            if iris.any():
                gt = np.clip((ey[iris] + F32(0.13)) / F32(0.24), F32(0.0), F32(1.0))[:, None]
                ic = eye_hi * (F32(1.0) - gt * F32(0.72)) + eye_lo * (gt * F32(0.72))
                pupil = iris & (((ex / F32(0.060)) ** 2 + ((ey + F32(0.005)) / F32(0.064)) ** 2) < F32(1.0))
                out[iris] = ic
                out[pupil] = eye_dark
                em[iris] = eye_hi * F32(eye_glow)

            # Big crisp white anime specular catchlight (+ extra sparkle when hungry near cake!)
            sp_r = F32(0.056) if ex_k == "sparkle" else F32(0.048)
            spark = in_eye & (((ex + F32(0.052)) ** 2 + (ey - F32(0.025)) ** 2) < (sp_r * sp_r))
            out[spark] = white
            em[spark] = white * F32(0.45)
            if ex_k == "sparkle":
                sp2 = in_eye & (((ex - F32(0.050)) ** 2 + (ey + F32(0.055)) ** 2) < F32(0.032 ** 2))
                out[sp2] = white
                em[sp2] = white * F32(0.42)

        # Crisp dark upper lash line
        lash = face_mask & (np.abs(ex) < F32(0.215)) & (ey >= lid_y - F32(0.026)) & (ey <= lid_y + F32(0.052))
        out[lash] = eye_dark

        # Dipsy's signature round wire-frame glasses!
        if glasses_col is not None:
            gr = np.hypot(ex, ey + F32(0.015))
            ring = face_mask & (gr >= F32(0.195)) & (gr <= F32(0.242))
            out[ring] = glasses_col

    if glasses_col is not None:
        # Thin nose-bridge bar connecting Dipsy's round glasses
        bridge = face_mask & (np.abs(lx) <= F32(0.095)) & (np.abs(ly - F32(0.27)) <= F32(0.025))
        out[bridge] = glasses_col

    # Cute tiny closed smile when mouth wedge is shut (e.g., during warm hug!)
    if mouth_closed_smile:
        mx = lx
        my = ly + F32(0.12)
        if ex_k in ("hug", "happy", "hype"):
            # Cheerful wide 'w' / cat-smile grin
            sc = F32(0.050) * (mx / F32(0.16)) ** 2 - F32(0.025)
            ml = face_mask & (np.abs(mx) < F32(0.18)) & (np.abs(my - sc) < F32(0.036))
            out[ml] = eye_dark
        else:
            sc = F32(0.035) * (mx / F32(0.14)) ** 2 - F32(0.015)
            ml = face_mask & (np.abs(mx) < F32(0.15)) & (np.abs(my - sc) < F32(0.030))
            out[ml] = eye_dark


def _make_pac_orb_shader(girl: str, expr: str, mouth_open: float):
    """Build per-girl Pac-orb surface shader: face window + bangs + signature orb body!"""
    g = girl.lower()
    closed_smile = mouth_open <= 0.055

    if g == "gemma":
        body_col = _ch.GEMMA["hair"]
        body_sh = _ch.GEMMA["hair_sh"]
        hair = _ch.GEMMA["hair"]
        hair_hi = _ch.GEMMA["hair_hi"]
        hair_sh = _ch.GEMMA["hair_sh"]
        skin = _ch.GEMMA["skin"]
        skin_sh = _ch.GEMMA["skin_sh"]
        blush = _ch.GEMMA["blush"]
        eye_hi, eye_lo, eye_dark = _ch.GEMMA["eye_hi"], _ch.GEMMA["eye_lo"], _ch.GEMMA["eye_dark"]
        white = _ch.GEMMA["white"]
        navy = _ch.GEMMA["navy_mid"]

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            # Soft sky-cyan glossy Pac-orb body with crisp sailor-white collar stripe on lower rim
            low = np.clip((-ly - F32(0.15)) * F32(1.2), F32(0.0), F32(0.55))
            out[:] = body_col * (F32(1.0) - low[:, None]) + body_sh * low[:, None]
            collar = (ly < F32(-0.56)) & (ly > F32(-0.72))
            out[collar] = white
            trim = (ly <= F32(-0.72))
            out[trim] = navy

            # Front anime face window + wavy sky-cyan bangs
            bangs_y = F32(0.45) + F32(0.05) * np.cos(lx * F32(10.0)) + F32(0.04) * np.exp(-np.square(lx * F32(6.5)))
            face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.68)) & (ly < bangs_y) & (ly > F32(-0.52))
            if face_win.any():
                chin = np.clip((-ly[face_win] - F32(0.20)) * F32(1.2), F32(0.0), F32(0.35))
                out[face_win] = skin * (F32(1.0) - chin[:, None]) + skin_sh * chin[:, None]
            # Glossy wavy hair sheen across upper crown & back
            is_hair = (~face_win) & (ly > F32(-0.56))
            if is_hair.any():
                ring = np.exp(-np.square((ly[is_hair] - F32(0.56)) * F32(4.2))) * F32(0.58)
                out[is_hair] = out[is_hair] * (F32(1.0) - ring[:, None]) + hair_hi * ring[:, None]

            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
                blush_col=blush, white=white, expr=expr, smug_default=True,
                mouth_closed_smile=closed_smile,
            )
            return out, em

        return fn

    if g == "neon":
        hair = _ch.NEON["hair"]
        hair_hi = _ch.NEON["hair_hi"]
        hair_dark = _ch.NEON["hair_dark"]
        cyan = _ch.NEON["cyan"]
        pink = _ch.NEON["pink"]
        skin = _ch.NEON["skin"]
        skin_sh = _ch.NEON["skin_sh"]
        blush = _ch.NEON["blush"]
        eye_hi, eye_lo, eye_dark = _ch.NEON["eye_hi"], _ch.NEON["eye_lo"], _ch.NEON["eye_dark"]
        white = _ch.NEON["white"]

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            low = np.clip((-ly - F32(0.10)) * F32(1.2), F32(0.0), F32(0.60))
            out[:] = hair * (F32(1.0) - low[:, None]) + hair_dark * low[:, None]
            # Glowing electric-cyan left streak & hot-magenta right streak wrapping orb!
            c_band = (lx < F32(-0.48)) & (ly < F32(0.45)) & (ly > F32(-0.55))
            p_band = (lx > F32(0.48)) & (ly < F32(0.45)) & (ly > F32(-0.55))
            out[c_band] = cyan
            em[c_band] = cyan * F32(0.42)
            out[p_band] = pink
            em[p_band] = pink * F32(0.42)

            bangs_y = F32(0.46) + F32(0.07) * np.cos((np.abs(lx) - F32(0.28)) * F32(5.5))
            face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.65)) & (ly < bangs_y) & (ly > F32(-0.52))
            if face_win.any():
                out[face_win] = skin
                em[face_win] = F32(0.0)
            is_top = (~face_win) & (~c_band) & (~p_band)
            if is_top.any():
                ring = np.exp(-np.square((ly[is_top] - F32(0.55)) * F32(4.4))) * F32(0.55)
                out[is_top] = out[is_top] * (F32(1.0) - ring[:, None]) + hair_hi * ring[:, None]

            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
                blush_col=blush, white=white, expr=expr, smug_default=False,
                eye_glow=0.38, mouth_closed_smile=closed_smile,
            )
            return out, em

        return fn

    if g == "mini":
        hair_l = _pal_color("MINI", _FALLBACK_MINI, "hair_l", "hair_black", "black")
        hair_l_hi = _pal_color("MINI", _FALLBACK_MINI, "hair_l_hi", "black_hi")
        hair_r = _pal_color("MINI", _FALLBACK_MINI, "hair_r", "hair_white", "white")
        hair_r_sh = _pal_color("MINI", _FALLBACK_MINI, "hair_r_sh", "collar_sh")
        teal = _pal_color("MINI", _FALLBACK_MINI, "teal", "accent")
        skin = _pal_color("MINI", _FALLBACK_MINI, "skin")
        blush = _pal_color("MINI", _FALLBACK_MINI, "blush")
        eye_hi = _pal_color("MINI", _FALLBACK_MINI, "eye_hi", "eye")
        eye_lo = _pal_color("MINI", _FALLBACK_MINI, "eye_lo")
        eye_dark = _pal_color("MINI", _FALLBACK_MINI, "eye_dark")
        white = _FALLBACK_MINI["white"]

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            # Iconic 50/50 split jet-black (viewer-left, lx < 0) & snowy-white (viewer-right, lx >= 0)!
            is_left = lx < F32(0.0)
            out[is_left] = hair_l
            out[~is_left] = hair_r
            # Crisp glossy highlight band + sporty glowing teal center/waist stripe!
            hi_l = is_left & (np.abs(ly - F32(0.55)) < F32(0.14))
            out[hi_l] = hair_l_hi
            sh_r = (~is_left) & (ly < F32(-0.35))
            out[sh_r] = hair_r_sh
            stripe = (np.abs(ly + F32(0.58)) < F32(0.09)) | ((lz < F32(0.25)) & (np.abs(lx) < F32(0.075)))
            out[stripe] = teal
            em[stripe] = teal * F32(0.45)

            bangs_y = F32(0.45) + F32(0.05) * np.cos(lx * F32(8.5))
            face_win = (lz > F32(0.30)) & (np.abs(lx) < F32(0.64)) & (ly < bangs_y) & (ly > F32(-0.52))
            if face_win.any():
                out[face_win] = skin
                em[face_win] = F32(0.0)

            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
                blush_col=blush, white=white, expr=expr, smug_default=False,
                eye_glow=0.32, mouth_closed_smile=closed_smile,
            )
            return out, em

        return fn

    if g == "dipsy":
        hair = _pal_color("DIPSY", _FALLBACK_DIPSY, "hair")
        hair_hi = _pal_color("DIPSY", _FALLBACK_DIPSY, "hair_hi")
        blue = _pal_color("DIPSY", _FALLBACK_DIPSY, "blue", "qipao", "accent")
        blue_hi = _pal_color("DIPSY", _FALLBACK_DIPSY, "blue_hi")
        gold = _pal_color("DIPSY", _FALLBACK_DIPSY, "gold")
        fw = _FALLBACK_DIPSY["flower_w"]
        glasses = _FALLBACK_DIPSY["glasses"]
        skin = _pal_color("DIPSY", _FALLBACK_DIPSY, "skin")
        blush = _pal_color("DIPSY", _FALLBACK_DIPSY, "blush")
        eye_hi = _pal_color("DIPSY", _FALLBACK_DIPSY, "eye_hi")
        eye_lo = _pal_color("DIPSY", _FALLBACK_DIPSY, "eye_lo")
        eye_dark = _pal_color("DIPSY", _FALLBACK_DIPSY, "eye_dark")
        white = _FALLBACK_DIPSY["white"]

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            # Royal-blue porcelain qipao orb body with white ocean-wave lower hem & gold floral motif
            out[:] = blue
            wave_y = F32(-0.46) + F32(0.07) * np.sin(np.arctan2(lx, lz) * F32(7.0))
            out[ly < wave_y] = fw
            gold_trim = np.abs(ly - wave_y - F32(0.08)) < F32(0.055)
            out[gold_trim] = gold
            em[gold_trim] = gold * F32(0.25)

            # Espresso-black crown hair + wispy bangs
            bangs_y = F32(0.46) + F32(0.045) * np.cos(lx * F32(11.0))
            is_crown = (ly > bangs_y) | ((lz < F32(0.18)) & (ly > F32(0.05)))
            out[is_crown] = hair
            hi = is_crown & (np.abs(ly - F32(0.62)) < F32(0.13))
            out[hi] = hair_hi
            em[is_crown] = F32(0.0)

            face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.66)) & (ly <= bangs_y) & (ly > F32(-0.52))
            if face_win.any():
                out[face_win] = skin
                em[face_win] = F32(0.0)

            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
                blush_col=blush, white=white, expr=expr, smug_default=False,
                eye_glow=0.18, glasses_col=glasses, mouth_closed_smile=closed_smile,
            )
            return out, em

        return fn

    if g == "kimi":
        hair = _pal_color("KIMI", _FALLBACK_KIMI, "hair")
        hair_hi = _pal_color("KIMI", _FALLBACK_KIMI, "hair_hi")
        hair_sh = _pal_color("KIMI", _FALLBACK_KIMI, "hair_sh")
        black = _pal_color("KIMI", _FALLBACK_KIMI, "black", "outfit")
        pearl = _FALLBACK_KIMI["pearl"]
        skin = _pal_color("KIMI", _FALLBACK_KIMI, "skin")
        blush = _pal_color("KIMI", _FALLBACK_KIMI, "blush")
        eye_hi = _pal_color("KIMI", _FALLBACK_KIMI, "eye_hi")
        eye_lo = _pal_color("KIMI", _FALLBACK_KIMI, "eye_lo")
        eye_dark = _pal_color("KIMI", _FALLBACK_KIMI, "eye_dark")
        white = _FALLBACK_KIMI["white"]

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            # Glossy platinum silver-white hair dome + sleek monochrome black/white lower orb trim!
            low = np.clip((-ly - F32(0.05)) * F32(1.0), F32(0.0), F32(0.45))
            out[:] = hair * (F32(1.0) - low[:, None]) + hair_sh * low[:, None]
            # Sleek black stage band with crisp white diagonal sash stripes at bottom
            band = ly < F32(-0.46)
            stripe = band & (np.sin((lx + lz) * F32(14.0)) > F32(0.35))
            out[band] = black
            out[stripe] = pearl
            ring = (~band) & (np.abs(ly - F32(0.58)) < F32(0.16))
            out[ring] = hair_hi
            em[ring] = hair_hi * F32(0.14)

            bangs_y = F32(0.45) + F32(0.055) * np.cos(lx * F32(9.0))
            face_win = (lz > F32(0.30)) & (np.abs(lx) < F32(0.65)) & (ly < bangs_y) & (ly > F32(-0.50))
            if face_win.any():
                out[face_win] = skin
                em[face_win] = F32(0.0)

            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
                blush_col=blush, white=white, expr=expr, smug_default=False,
                eye_glow=0.22, mouth_closed_smile=closed_smile,
            )
            return out, em

        return fn

    if g == "chonk":
        hair = _pal_color("CHONK", _FALLBACK_CHONK, "hair", "accent")
        hair_hi = _pal_color("CHONK", _FALLBACK_CHONK, "hair_hi")
        ma = _FALLBACK_CHONK["mosaic_a"]
        mb = _FALLBACK_CHONK["mosaic_b"]
        mc = _FALLBACK_CHONK["mosaic_c"]
        collar = _pal_color("CHONK", _FALLBACK_CHONK, "collar")
        skin = _pal_color("CHONK", _FALLBACK_CHONK, "skin")
        blush = _pal_color("CHONK", _FALLBACK_CHONK, "blush")
        eye_hi = _pal_color("CHONK", _FALLBACK_CHONK, "eye_hi")
        eye_lo = _pal_color("CHONK", _FALLBACK_CHONK, "eye_lo")
        eye_dark = _pal_color("CHONK", _FALLBACK_CHONK, "eye_dark")
        white = _FALLBACK_CHONK["white"]

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            # Signature fiery orange-gold-crimson pixelated mosaic on lower/back orb!
            ang = np.arctan2(lx, lz)
            cell_u = np.floor(ang * F32(5.0)).astype(np.int32)
            cell_v = np.floor(ly * F32(7.0)).astype(np.int32)
            pat = (cell_u * 3 + cell_v * 5) % 3
            out[:] = np.where((pat == 0)[:, None], ma, np.where((pat == 1)[:, None], mb, mc))
            # Fiery ginger-orange hair crown on top
            bangs_y = F32(0.44) + F32(0.07) * np.sin(lx * F32(13.0))
            is_top = ly > bangs_y
            out[is_top] = hair
            hi = is_top & (ly > F32(0.62))
            out[hi] = hair_hi
            # Red collar band right at bottom hem
            is_col = (ly < F32(-0.56)) & (ly > F32(-0.74))
            out[is_col] = collar

            face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.66)) & (ly <= bangs_y) & (ly > F32(-0.54))
            if face_win.any():
                out[face_win] = skin

            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
                blush_col=blush, white=white, expr=expr, smug_default=False,
                eye_glow=0.30, mouth_closed_smile=closed_smile,
            )
            return out, em

        return fn

    # Default / "inky"
    hair = _pal_color("INKY", _FALLBACK_INKY, "hair")
    hair_hi = _pal_color("INKY", _FALLBACK_INKY, "hair_hi")
    ink = _FALLBACK_INKY["ink"]
    body = _pal_color("INKY", _FALLBACK_INKY, "body", "top")
    violet = _pal_color("INKY", _FALLBACK_INKY, "violet", "accent")
    skin = _pal_color("INKY", _FALLBACK_INKY, "skin")
    blush = _pal_color("INKY", _FALLBACK_INKY, "blush")
    eye_hi = _pal_color("INKY", _FALLBACK_INKY, "eye_hi")
    eye_lo = _pal_color("INKY", _FALLBACK_INKY, "eye_lo")
    eye_dark = _pal_color("INKY", _FALLBACK_INKY, "eye_dark")
    white = _FALLBACK_INKY["white"]

    def fn_inky(lx, ly, lz):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)
        # Lavender-grey body with violet accent & glossy dripping black-ink lower rim!
        out[:] = body
        drip_y = F32(-0.36) + F32(0.11) * np.sin(np.arctan2(lx, lz) * F32(7.0) + F32(0.8))
        out[ly < drip_y] = ink
        v_stripe = np.abs(ly - drip_y - F32(0.06)) < F32(0.05)
        out[v_stripe] = violet
        em[v_stripe] = violet * F32(0.35)

        bangs_y = F32(0.46) + F32(0.04) * np.cos(lx * F32(12.0))
        is_hair = (ly > bangs_y) | ((lz < F32(0.20)) & (ly > F32(-0.20)))
        out[is_hair] = hair
        hi = is_hair & (np.abs(ly - F32(0.58)) < F32(0.13))
        out[hi] = hair_hi
        em[is_hair] = F32(0.0)

        face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.66)) & (ly <= bangs_y) & (ly > F32(-0.50))
        if face_win.any():
            out[face_win] = skin
            em[face_win] = F32(0.0)

        _paint_pac_face(
            lx, ly, lz, out, em, face_win,
            eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
            blush_col=blush, white=white, expr=expr, smug_default=False,
            eye_glow=0.38, mouth_closed_smile=closed_smile,
        )
        return out, em

    return fn_inky


# -----------------------------------------------------------------------------
# Master Pac-Girl 3D Builder (Orb + Custom 3D Hair + Accessories + Hug Arms!)
# -----------------------------------------------------------------------------
_G_BADGE_SHADER = _ch._make_g_badge_shader()


def draw_pac_girl_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    name: str,
    pos,
    yaw: float = 0.0,
    scale: float = 1.0,
    mouth_open: float = 0.24,
    expr: str = "idle",
    squash: float = 0.0,
    hop_y: float = 0.0,
    hug_amt: float = 0.0,
    sway: float = 0.0,
    t: float = 0.0,
    light_dir=(0.38, 0.80, 0.46),
    light_col=(1.0, 0.96, 0.92),
    amb_sky=(0.34, 0.36, 0.46),
    amb_gnd=(0.18, 0.14, 0.20),
    point_lights=(),
) -> None:
    """Render an irresistibly cute Pac-Man-ified 3D chibi girl onto `fb`.

    `pos` is ground contact `(x, 0, z)` on the bakery maze floor.
    """
    g = name.lower()
    sc = float(scale)
    base_r = 0.56 * sc
    sq = float(max(-0.22, min(0.25, squash)))
    rx = base_r * (1.06 + 0.55 * sq)
    ry = base_r * (0.96 - 0.65 * sq)
    rz = base_r * (1.04 + 0.35 * sq)

    p_ground = v3(pos)
    orb_c = np.array([p_ground[0], p_ground[1] + ry + 0.06 * sc + hop_y * sc, p_ground[2]], F32)
    roll = 0.09 * math.sin(t * 7.5 + sway) * (1.0 - 0.7 * hug_amt)
    pitch = -0.05 * mouth_open + 0.06 * hug_amt
    R = rot_ypr(yaw, pitch, roll)

    # 1) Main plump glossy chomping Pac-orb!
    rim_col = get_girl_accent(g) * F32(0.85) + v3(0.25, 0.25, 0.25)
    shader = _make_pac_orb_shader(g, expr, mouth_open)
    draw_pac_orb_3d(
        fb, cam, orb_c, (rx, ry, rz), R, mouth_open, shader,
        light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
        point_lights=point_lights, spec=0.28, spec_power=28.0,
        rim_color=rim_col, rim_strength=0.24,
    )

    # 2) Tiny cute bouncing chibi feet underneath orb
    foot_col = {
        "gemma": _ch.GEMMA["navy_mid"],
        "neon": _ch.NEON["pink"],
        "mini": _FALLBACK_MINI["teal"],
        "dipsy": _FALLBACK_DIPSY["blue"],
        "kimi": _FALLBACK_KIMI["black"],
        "chonk": _FALLBACK_CHONK["collar"],
        "inky": _FALLBACK_INKY["ink"],
    }.get(g, _ch.GEMMA["navy_mid"])
    step = math.sin(t * 11.5 + sway) * 0.10 * (1.0 - hug_amt)
    for sx in (-0.23, 0.23):
        f_off = step if sx < 0 else -step
        fc = _xform(orb_c, R, sc, sx, -0.50 + max(0.0, f_off * 0.45), 0.08 + f_off)
        draw_ellipsoid_3d(
            fb, cam, fc, (0.13 * sc, 0.085 * sc, 0.16 * sc), foot_col, rot=R,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec=0.18,
        )

    # 3) Adorable stubby chibi hugging arms (tucked neatly at lower-sides so they frame hugs cleanly!)
    if hug_amt > 0.05:
        skin_c = _ch.GEMMA["skin"]
        a_col = get_girl_accent(g) * F32(0.70) + skin_c * F32(0.30)
        reach = float(min(1.0, hug_amt))
        for sx in (-1.0, 1.0):
            sh = _xform(orb_c, R, sc, sx * 0.54, -0.14, 0.08)
            hnd = _xform(orb_c, R, sc, sx * (0.48 - 0.14 * reach), -0.10 + 0.04 * reach, 0.14 + 0.28 * reach)
            draw_capsule_3d(
                fb, cam, sh, hnd, 0.088 * sc, a_col, r1=0.078 * sc, color_b=skin_c,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.16,
            )

    # 4) Signature 3D hair & iconic accessories per girl!
    sw = 0.07 * math.sin(t * 5.2 + sway)
    if g == "gemma":
        # Flowing wavy sky-cyan side cheek-locks & smooth back hair locks (matches turnaround sheet!)
        for sx in (-1.0, 1.0):
            p0 = _xform(orb_c, R, sc, sx * 0.48, 0.26, 0.12)
            p1 = _xform(orb_c, R, sc, sx * (0.61 + 0.04 * sw), -0.22, 0.06)
            draw_capsule_3d(
                fb, cam, p0, p1, 0.135 * sc, _ch.GEMMA["hair"], r1=0.095 * sc, color_b=_ch.GEMMA["hair_sh"],
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.22,
            )
        # Sleek curved sky-cyan back hair curtain hugging orb cleanly from under beret
        for sx in (-0.32, -0.16, 0.0, 0.16, 0.32):
            zb = -0.34 - 0.10 * (1.0 - sx * sx * 4.0)
            b0 = _xform(orb_c, R, sc, sx, 0.28, zb)
            b1 = _xform(orb_c, R, sc, sx * 1.12 + sw * 0.4, -0.26, zb - 0.09)
            draw_capsule_3d(
                fb, cam, b0, b1, 0.145 * sc, _ch.GEMMA["hair"], r1=0.115 * sc, color_b=_ch.GEMMA["hair_sh"],
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.20,
            )
        # Tilted deep-navy beret perched jauntily on top!
        R_beret = R @ rot_ypr(0.0, -0.24, -0.22)
        beret_c = _xform(orb_c, R, sc, 0.06, 0.56, -0.04)
        draw_ellipsoid_3d(
            fb, cam, beret_c, (0.56 * sc, 0.21 * sc, 0.54 * sc), _ch.GEMMA["beret"], rot=R_beret,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec=0.14, rim_color=_ch.GEMMA["beret_hi"], rim_strength=0.28,
        )
        # Crisp white-rimmed 4-color `G` pin tucked cleanly on front-left of beret!
        pin_c = _xform(orb_c, R, sc, -0.28, 0.54, 0.37)
        R_pin = R @ rot_ypr(-0.36, -0.18, 0.0)
        draw_ellipsoid_3d(
            fb, cam, pin_c, (0.145 * sc, 0.145 * sc, 0.048 * sc), _ch.GEMMA["white"], rot=R_pin,
            surface_fn=_G_BADGE_SHADER,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec=0.30,
        )
        # Cute dark navy sailor bow tucked at chin/front-bottom!
        bow_k = _xform(orb_c, R, sc, 0.0, -0.46, 0.44)
        draw_ellipsoid_3d(
            fb, cam, bow_k, 0.075 * sc, _ch.GEMMA["navy_dark"], rot=R,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights,
        )
        for sx in (-1.0, 1.0):
            bl = _xform(orb_c, R, sc, sx * 0.16, -0.49, 0.42)
            draw_ellipsoid_3d(
                fb, cam, bl, (0.13 * sc, 0.08 * sc, 0.06 * sc), _ch.GEMMA["navy_mid"], rot=R,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights,
            )

    elif g == "neon":
        # Sweeping twin glowing electric-cyan (left) & hot-magenta (right) hair ribbons!
        for sx, col_s in ((-1.0, _ch.NEON["cyan"]), (1.0, _ch.NEON["pink"])):
            p0 = _xform(orb_c, R, sc, sx * 0.46, 0.36, 0.02)
            p1 = _xform(orb_c, R, sc, sx * 0.68, 0.10 + sw * 0.5, -0.34)
            p2 = _xform(orb_c, R, sc, sx * (0.76 + sw), -0.18 + sw, -0.72)
            draw_capsule_3d(
                fb, cam, p0, p1, 0.115 * sc, _ch.NEON["hair"], r1=0.095 * sc, color_b=col_s,
                mat_id=MAT_GLOW, emissive=0.45,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.25,
            )
            draw_capsule_3d(
                fb, cam, p1, p2, 0.092 * sc, col_s, r1=0.055 * sc,
                mat_id=MAT_GLOW, emissive=0.72,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.25,
            )
            # Cute glowing cyber hair-ring clip
            clip = _xform(orb_c, R, sc, sx * 0.50, 0.38, 0.14)
            draw_ellipsoid_3d(
                fb, cam, clip, 0.095 * sc, col_s, rot=R, mat_id=MAT_GLOW, emissive=0.82,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights,
            )

    elif g == "mini":
        # Unmistakable 50/50 split short bob: left jet-black, right snowy-white + teal hair clip!
        hl = _pal_color("MINI", _FALLBACK_MINI, "hair_l", "black")
        hr = _pal_color("MINI", _FALLBACK_MINI, "hair_r", "white")
        teal = _pal_color("MINI", _FALLBACK_MINI, "teal", "accent")
        # Left jet-black bob volume
        draw_capsule_3d(
            fb, cam,
            _xform(orb_c, R, sc, -0.44, 0.34, 0.08),
            _xform(orb_c, R, sc, -0.58, -0.22, 0.05),
            0.16 * sc, hl, r1=0.14 * sc,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec=0.28,
        )
        # Right snowy-white bob volume
        draw_capsule_3d(
            fb, cam,
            _xform(orb_c, R, sc, 0.44, 0.34, 0.08),
            _xform(orb_c, R, sc, 0.58, -0.22, 0.05),
            0.16 * sc, hr, r1=0.14 * sc,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec=0.22,
        )
        # Glowing teal sporty hair-barrette right on the split crest
        draw_capsule_3d(
            fb, cam,
            _xform(orb_c, R, sc, -0.22, 0.52, 0.30),
            _xform(orb_c, R, sc, -0.04, 0.54, 0.34),
            0.052 * sc, teal, mat_id=MAT_GLOW, emissive=0.72,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights,
        )

    elif g == "dipsy":
        # Twin Chinese buns (odango) + royal-blue & white flowers + hanging gold tassels!
        hair_d = _pal_color("DIPSY", _FALLBACK_DIPSY, "hair")
        blue_d = _pal_color("DIPSY", _FALLBACK_DIPSY, "blue", "accent")
        gold_d = _pal_color("DIPSY", _FALLBACK_DIPSY, "gold")
        fw = _FALLBACK_DIPSY["flower_w"]
        for sx in (-1.0, 1.0):
            bun = _xform(orb_c, R, sc, sx * 0.48, 0.52, -0.02)
            draw_ellipsoid_3d(
                fb, cam, bun, (0.21 * sc, 0.21 * sc, 0.19 * sc), hair_d, rot=R,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.24,
            )
            # Royal-blue & white hair flower on front of bun
            fl = _xform(orb_c, R, sc, sx * 0.44, 0.52, 0.17)
            draw_ellipsoid_3d(
                fb, cam, fl, (0.115 * sc, 0.115 * sc, 0.065 * sc), blue_d, rot=R,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.22, emissive=0.22,
            )
            fl_c = _xform(orb_c, R, sc, sx * 0.44, 0.52, 0.22)
            draw_ellipsoid_3d(
                fb, cam, fl_c, 0.055 * sc, fw, rot=R,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, emissive=0.25,
            )
            # Hanging gold & royal-blue tassel swaying gently
            t0 = _xform(orb_c, R, sc, sx * 0.56, 0.36, 0.08)
            t1 = _xform(orb_c, R, sc, sx * (0.64 + sw * 0.7), 0.04, 0.02 - abs(sw))
            draw_capsule_3d(
                fb, cam, t0, t1, 0.042 * sc, gold_d, r1=0.058 * sc, color_b=blue_d,
                emissive=0.28,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.35,
            )

    elif g == "kimi":
        # Long flowing platinum silver-white hair sweeping behind her + sleek black/white K-bow!
        hk = _pal_color("KIMI", _FALLBACK_KIMI, "hair")
        hk_hi = _pal_color("KIMI", _FALLBACK_KIMI, "hair_hi")
        blk = _pal_color("KIMI", _FALLBACK_KIMI, "black")
        for sx in (-1.0, 0.0, 1.0):
            p0 = _xform(orb_c, R, sc, sx * 0.36, 0.34, -0.22)
            p1 = _xform(orb_c, R, sc, sx * 0.46 + sw * 0.8, 0.04, -0.66)
            p2 = _xform(orb_c, R, sc, sx * 0.42 + sw * 1.6, -0.20, -1.04)
            draw_capsule_3d(
                fb, cam, p0, p1, 0.17 * sc, hk_hi, r1=0.14 * sc, color_b=hk,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.30,
            )
            draw_capsule_3d(
                fb, cam, p1, p2, 0.135 * sc, hk, r1=0.075 * sc, color_b=hk_hi,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.26,
            )
        # Sleek monochrome black & white bow perched proudly on crown
        bow_c = _xform(orb_c, R, sc, 0.34, 0.52, 0.16)
        draw_ellipsoid_3d(
            fb, cam, bow_c, (0.21 * sc, 0.12 * sc, 0.095 * sc), blk, rot=R,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec=0.24,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform(orb_c, R, sc, 0.34, 0.52, 0.24), 0.065 * sc, hk_hi, rot=R,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, emissive=0.30,
        )

    elif g == "chonk":
        # Fluffy pointed fiery-orange cat ears + cream inner ear + bright gold bell on red collar!
        hc = _pal_color("CHONK", _FALLBACK_CHONK, "hair", "accent")
        hc_hi = _pal_color("CHONK", _FALLBACK_CHONK, "hair_hi")
        ear_in = _FALLBACK_CHONK["ear_in"]
        bell = _FALLBACK_CHONK["bell"]
        for sx in (-1.0, 1.0):
            e_base = _xform(orb_c, R, sc, sx * 0.34, 0.44, 0.02)
            e_tip = _xform(orb_c, R, sc, sx * 0.54, 0.86, 0.05)
            draw_capsule_3d(
                fb, cam, e_base, e_tip, 0.16 * sc, hc, r1=0.048 * sc, color_b=hc_hi,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.18,
            )
            # Soft cream inner ear triangle highlight
            in_b = _xform(orb_c, R, sc, sx * 0.35, 0.48, 0.12)
            in_t = _xform(orb_c, R, sc, sx * 0.48, 0.75, 0.10)
            draw_capsule_3d(
                fb, cam, in_b, in_t, 0.088 * sc, ear_in, r1=0.028 * sc,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.10,
            )
        # Gleaming golden cat bell at chin front!
        bell_c = _xform(orb_c, R, sc, 0.0, -0.47, 0.48)
        draw_ellipsoid_3d(
            fb, cam, bell_c, 0.115 * sc, bell, rot=R, mat_id=MAT_METAL,
            emissive=0.35, spec=0.72, spec_power=36.0,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights,
        )

    else:
        # Pac-Inky: glossy jet-black side hair locks + cute glossy dripping black-ink wisps!
        hi = _pal_color("INKY", _FALLBACK_INKY, "hair")
        ink_c = _FALLBACK_INKY["ink"]
        ink_hi = _FALLBACK_INKY["ink_hi"]
        for sx in (-1.0, 1.0):
            draw_capsule_3d(
                fb, cam,
                _xform(orb_c, R, sc, sx * 0.46, 0.32, 0.08),
                _xform(orb_c, R, sc, sx * 0.58, -0.26, 0.02),
                0.145 * sc, hi, r1=0.095 * sc,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.52, spec_power=36.0,
            )
            # Glossy dripping ink tendril trailing softly down/back
            d0 = _xform(orb_c, R, sc, sx * 0.28, -0.32, -0.36)
            d1 = _xform(orb_c, R, sc, sx * (0.34 + sw), -0.52, -0.66)
            draw_capsule_3d(
                fb, cam, d0, d1, 0.090 * sc, ink_c, r1=0.048 * sc,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec=0.80, spec_power=48.0,
            )
        # Cute shiny ink puddle droplet right under her back hem
        draw_ellipsoid_3d(
            fb, cam, _xform(orb_c, R, sc, 0.0, -0.52, -0.42), (0.30 * sc, 0.05 * sc, 0.28 * sc),
            ink_c, rot=R, spec=0.85, spec_power=44.0, rim_color=ink_hi, rim_strength=0.38,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights,
        )


# -----------------------------------------------------------------------------
# Delicious 3D Bakery Treats (Shortcakes, Giant Cakes, Donuts, Cupcakes, Matcha)
# -----------------------------------------------------------------------------
_CREAM = hex_rgb("#fff9f0")
_CREAM_SH = hex_rgb("#f0dcc8")
_BERRY_PINK = hex_rgb("#ff6ea0")
_BERRY_RED = hex_rgb("#f02848")
_LEAF_GREEN = hex_rgb("#34c85a")
_CHOCO = hex_rgb("#542c1c")
_DOUGH = hex_rgb("#e8a85c")
_MATCHA = hex_rgb("#4cb85a")
_MATCHA_DARK = hex_rgb("#2e7a3c")
_PLATE_W = hex_rgb("#f4f6fc")
_GOLD_CAKE = hex_rgb("#ffd64e")
_CANDLE_FLAME = hex_rgb("#ffbe3c")
_SPRINKLE_COLS = (
    hex_rgb("#4ef0ff"),
    hex_rgb("#ffeb48"),
    hex_rgb("#ff5cb0"),
    hex_rgb("#68ff8a"),
    hex_rgb("#ffffff"),
)


def _cake_stripe_shader(top_col: np.ndarray, stripe_col: np.ndarray, bot_col: np.ndarray):
    def fn(lx, ly, lz, base):
        out = np.where((np.abs(ly) < F32(0.22))[:, None], stripe_col, np.where((ly >= F32(0.22))[:, None], top_col, bot_col))
        return out.astype(F32), None
    return fn


def draw_treat_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    kind: str,
    pos,
    scale: float = 1.0,
    t: float = 0.0,
    bite_frac: float = 0.0,
    light_dir=(0.38, 0.80, 0.46),
    light_col=(1.0, 0.96, 0.92),
    amb_sky=(0.34, 0.36, 0.46),
    amb_gnd=(0.18, 0.14, 0.20),
    point_lights=(),
) -> None:
    """Draw a mouth-watering 3D procedural bakery treat at floor `pos`."""
    sc = float(scale) * max(0.35, 1.0 - 0.55 * float(bite_frac))
    p = v3(pos)
    bob = 0.03 * math.sin(t * 3.8 + float(p[0]) * 0.7) * sc
    kw = dict(
        light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
        point_lights=point_lights,
    )

    if kind == "shortcake":
        # Porcelain dessert plate
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, 0.04 * sc, 0.0), (0.64 * sc, 0.05 * sc, 0.64 * sc), _PLATE_W, spec=0.45, **kw)
        # Main whipped-cream cake tier with strawberry jam center stripe!
        draw_ellipsoid_3d(
            fb, cam, p + v3(0.0, 0.30 * sc + bob, 0.0), (0.48 * sc, 0.26 * sc, 0.48 * sc), _CREAM,
            surface_fn=_cake_stripe_shader(_CREAM, _BERRY_PINK, _CREAM_SH),
            spec=0.22, **kw,
        )
        # Upper cream crown + 3 bright ruby strawberries!
        for k in range(3):
            ang = k * (math.tau / 3.0) + t * 0.35
            sx = math.cos(ang) * 0.24 * sc
            sz = math.sin(ang) * 0.24 * sc
            draw_ellipsoid_3d(
                fb, cam, p + v3(sx, 0.58 * sc + bob, sz), (0.11 * sc, 0.13 * sc, 0.11 * sc),
                _BERRY_RED, spec=0.52, emissive=0.16, **kw,
            )
            draw_ellipsoid_3d(
                fb, cam, p + v3(sx, 0.69 * sc + bob, sz), (0.075 * sc, 0.035 * sc, 0.075 * sc),
                _LEAF_GREEN, mat_id=MAT_FOLIAGE, **kw,
            )
        # Lit birthday candle in the center!
        c0 = p + v3(0.0, 0.52 * sc + bob, 0.0)
        c1 = p + v3(0.0, 0.86 * sc + bob, 0.0)
        draw_capsule_3d(fb, cam, c0, c1, 0.045 * sc, _BERRY_PINK, color_b=_CREAM, spec=0.20, **kw)
        fl_h = 0.11 * sc * (0.90 + 0.18 * math.sin(t * 17.0))
        fl_c = c1 + v3(0.0, 0.10 * sc, 0.0)
        draw_ellipsoid_3d(
            fb, cam, fl_c, (0.065 * sc, fl_h, 0.065 * sc), _CANDLE_FLAME,
            mat_id=MAT_FLAME, emissive=1.45, **kw,
        )

    elif kind == "giant_cake":
        # Grand 3-tier celebration cake!
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, 0.06 * sc, 0.0), (0.94 * sc, 0.08 * sc, 0.94 * sc), _GOLD_CAKE, mat_id=MAT_METAL, spec=0.65, **kw)
        # Tier 1
        draw_ellipsoid_3d(
            fb, cam, p + v3(0.0, 0.34 * sc, 0.0), (0.76 * sc, 0.28 * sc, 0.76 * sc), _CREAM,
            surface_fn=_cake_stripe_shader(_CREAM, _BERRY_PINK, _CREAM_SH), spec=0.22, **kw,
        )
        # Tier 2
        draw_ellipsoid_3d(
            fb, cam, p + v3(0.0, 0.72 * sc, 0.0), (0.54 * sc, 0.23 * sc, 0.54 * sc), _BERRY_PINK,
            surface_fn=_cake_stripe_shader(_BERRY_PINK, _CREAM, _BERRY_PINK * F32(0.85)), spec=0.26, **kw,
        )
        # Tier 3 crown
        draw_ellipsoid_3d(
            fb, cam, p + v3(0.0, 1.02 * sc, 0.0), (0.34 * sc, 0.17 * sc, 0.34 * sc), _CREAM,
            spec=0.25, emissive=0.12, **kw,
        )
        # 4 glowing strawberries around middle ledge
        for k in range(4):
            ang = k * (math.tau / 4.0) + t * 0.45
            draw_ellipsoid_3d(
                fb, cam, p + v3(math.cos(ang) * 0.56 * sc, 0.62 * sc, math.sin(ang) * 0.56 * sc),
                (0.11 * sc, 0.13 * sc, 0.11 * sc), _BERRY_RED, spec=0.55, emissive=0.22, **kw,
            )
        # 3 festive lit candles on top!
        for k in range(3):
            ang = k * (math.tau / 3.0) + 0.3
            cx = math.cos(ang) * 0.15 * sc
            cz = math.sin(ang) * 0.15 * sc
            b0 = p + v3(cx, 1.14 * sc, cz)
            b1 = p + v3(cx, 1.48 * sc, cz)
            draw_capsule_3d(fb, cam, b0, b1, 0.040 * sc, _SPRINKLE_COLS[k], color_b=_CREAM, **kw)
            draw_ellipsoid_3d(
                fb, cam, b1 + v3(0.0, 0.10 * sc, 0.0), (0.068 * sc, 0.11 * sc, 0.068 * sc),
                _CANDLE_FLAME, mat_id=MAT_FLAME, emissive=1.55, **kw,
            )

    elif kind in ("donut_pink", "donut_choco"):
        glaze = _BERRY_PINK if kind == "donut_pink" else _CHOCO
        # Tilted appetizing torus ring of 9 glossy dough+glaze puffs so the donut hole reads clearly!
        R_d = rot_ypr(t * 0.9, 0.42, 0.14)
        dc = p + v3(0.0, 0.44 * sc + bob, 0.0)
        n_seg = 9
        ring_r = 0.34 * sc
        tube_r = 0.17 * sc
        for i in range(n_seg):
            ang = i * (math.tau / n_seg)
            loc = np.array([math.cos(ang) * ring_r, 0.0, math.sin(ang) * ring_r], F32)
            wp = dc + R_d @ loc
            # Warm golden dough underside + glossy glaze top
            draw_ellipsoid_3d(fb, cam, wp - R_d @ v3(0.0, 0.05 * sc, 0.0), tube_r * 0.96, _DOUGH, spec=0.14, **kw)
            draw_ellipsoid_3d(fb, cam, wp + R_d @ v3(0.0, 0.05 * sc, 0.0), tube_r * 0.95, glaze, spec=0.58, spec_power=36.0, emissive=0.10, **kw)
            if i % 2 == 0:
                sp_p = wp + R_d @ v3(0.0, tube_r * 0.95, 0.0)
                draw_ellipsoid_3d(
                    fb, cam, sp_p, 0.055 * sc, _SPRINKLE_COLS[i % len(_SPRINKLE_COLS)],
                    mat_id=MAT_GLOW, emissive=0.55, **kw,
                )

    elif kind == "cupcake":
        # Pastel fluted wrapper + tall pink/vanilla frosting swirl + cherry on top!
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, 0.22 * sc, 0.0), (0.36 * sc, 0.22 * sc, 0.36 * sc), hex_rgb("#78c8ff"), spec=0.14, **kw)
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, 0.44 * sc + bob, 0.0), (0.42 * sc, 0.16 * sc, 0.42 * sc), _BERRY_PINK, spec=0.30, emissive=0.12, **kw)
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, 0.60 * sc + bob, 0.0), (0.30 * sc, 0.14 * sc, 0.30 * sc), _CREAM, spec=0.28, **kw)
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, 0.74 * sc + bob, 0.0), (0.17 * sc, 0.11 * sc, 0.17 * sc), _BERRY_PINK, spec=0.30, **kw)
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, 0.88 * sc + bob, 0.0), 0.11 * sc, _BERRY_RED, spec=0.65, emissive=0.22, **kw)

    elif kind == "matcha_roll":
        # Lush matcha Swiss roll with cream spiral face + tiny strawberry on top!
        R_m = rot_ypr(0.35 + 0.2 * math.sin(t * 0.6), 0.0, 0.0)
        p0 = p + v3(0.0, 0.32 * sc + bob, 0.0) + R_m @ v3(-0.34 * sc, 0.0, 0.0)
        p1 = p + v3(0.0, 0.32 * sc + bob, 0.0) + R_m @ v3(0.34 * sc, 0.0, 0.0)
        draw_capsule_3d(fb, cam, p0, p1, 0.30 * sc, _MATCHA, color_b=_MATCHA_DARK, spec=0.18, **kw)
        # Snowy cream spiral disc visible on the sliced end!
        draw_ellipsoid_3d(fb, cam, p1 + R_m @ v3(0.06 * sc, 0.0, 0.0), (0.14 * sc, 0.22 * sc, 0.22 * sc), _CREAM, rot=R_m, spec=0.20, **kw)
        draw_ellipsoid_3d(fb, cam, p1 + R_m @ v3(0.11 * sc, 0.0, 0.0), (0.08 * sc, 0.11 * sc, 0.11 * sc), _MATCHA, rot=R_m, **kw)
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, 0.66 * sc + bob, 0.0), 0.11 * sc, _BERRY_RED, spec=0.52, emissive=0.18, **kw)

    else:
        # Pastel macaron (double cookie shells + bright cream filling!)
        mac_col = {
            "macaron_pink": hex_rgb("#ff8cc4"),
            "macaron_mint": hex_rgb("#76f0ba"),
            "macaron_lemon": hex_rgb("#ffe668"),
            "macaron_sky": hex_rgb("#78d8ff"),
        }.get(kind, hex_rgb("#ff98d0"))
        cy = 0.20 * sc + bob
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, cy - 0.07 * sc, 0.0), (0.30 * sc, 0.10 * sc, 0.30 * sc), mac_col, spec=0.24, emissive=0.14, **kw)
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, cy, 0.0), (0.28 * sc, 0.06 * sc, 0.28 * sc), _CREAM, emissive=0.18, **kw)
        draw_ellipsoid_3d(fb, cam, p + v3(0.0, cy + 0.07 * sc, 0.0), (0.30 * sc, 0.10 * sc, 0.30 * sc), mac_col, spec=0.34, emissive=0.18, **kw)


# -----------------------------------------------------------------------------
# True 3D Glowing Floating Heart (for Adorable Hug Events!)
# -----------------------------------------------------------------------------
def draw_heart_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    center,
    scale: float = 0.35,
    yaw: float = 0.0,
    color=None,
    emissive: float = 0.78,
    light_dir=(0.38, 0.80, 0.46),
    light_col=(1.0, 0.96, 0.92),
    amb_sky=(0.36, 0.34, 0.44),
    amb_gnd=(0.18, 0.14, 0.20),
    point_lights=(),
) -> None:
    """Draw a plump, glowing 3D floating heart (two tilted lobes + pointed heart tip)."""
    c = v3(center)
    sc = float(scale)
    col = hex_rgb("#ff5c9e") if color is None else v3(color)
    R = rot_ypr(yaw, 0.0, 0.0)
    kw = dict(
        mat_id=MAT_GLOW, emissive=emissive, spec=0.48,
        light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
        point_lights=point_lights,
    )
    tip = _xform(c, R, sc, 0.0, -0.44, 0.0)
    for sx in (-1.0, 1.0):
        lobe = _xform(c, R, sc, sx * 0.25, 0.16, 0.0)
        draw_ellipsoid_3d(fb, cam, lobe, (0.30 * sc, 0.30 * sc, 0.22 * sc), col, rot=R, **kw)
        draw_capsule_3d(fb, cam, lobe, tip, 0.24 * sc, col, r1=0.07 * sc, **kw)
