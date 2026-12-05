# SPDX-License-Identifier: AGPL-3.0-or-later
"""3D studio room, acoustic drum kit, and Whiplash comedy props for WhiplashScene.

Provides:
  - Three moody studio lighting looks ("conservatory", "carnegie_stage", "midnight_practice").
  - Fast vectorized analytic studio room renderer (hardwood floor reflections,
    acoustic slatted wood panels / crimson velvet drapes / midnight practice walls,
    overhead chiaroscuro spotlight cone falloff).
  - Precomputed Z-buffered 3D acoustic drum kit meshes (flexing bass kick drum,
    chrome snare, twin rack toms, floor tom, wobbling brass cymbals, chrome stands,
    drum throne, kick & hi-hat pedals) with exact world-space drumhead hit targets.
  - Iconic Whiplash props: brass sheet-music stand + fluttering loose score pages,
    folding metal chair (standing on floor OR hoisted dramatically overhead!),
    and walnut-and-brass ticking pyramid metronome synced to live beat phase.
"""

from __future__ import annotations

import math
import numpy as np

from ._gfx3d import (
    F32,
    I32,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_TERRAIN,
    MAT_WOOD,
    U8,
    Camera3D,
    FrameBuffer3D,
    draw_capsule_3d,
    draw_ellipsoid_3d,
    draw_line_3d,
    draw_volumetric_beam_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    v3,
)

# -----------------------------------------------------------------------------
# Variant visual looks & lighting palettes
# -----------------------------------------------------------------------------
LOOKS = {
    "conservatory": {
        "name": "Shaffer Studio · Gold",
        "wall_base": hex_rgb("#1c110a"),
        "wall_slat": hex_rgb("#482814"),
        "wall_groove": hex_rgb("#090503"),
        "wall_trim": hex_rgb("#9a7234"),
        "floor_a": hex_rgb("#1d1109"),
        "floor_b": hex_rgb("#140b06"),
        "ceiling": hex_rgb("#070504"),
        "rug_col": hex_rgb("#2c1214"),
        "rug_trim": hex_rgb("#9c7238"),
        "spot_col": np.array([1.22, 0.88, 0.42], F32),
        "beam_col": np.array([1.05, 0.74, 0.32], F32),
        "fill_col": np.array([0.48, 0.30, 0.14], F32),
        "rim_col": np.array([0.85, 0.56, 0.24], F32),
        "amb_sky": np.array([0.16, 0.11, 0.06], F32),
        "amb_gnd": np.array([0.07, 0.04, 0.025], F32),
        "drum_shell": hex_rgb("#6e181e"),
        "drum_shell_hi": hex_rgb("#982628"),
        "drum_head": hex_rgb("#f0e3c8"),
        "cymbal": hex_rgb("#d8aa48"),
        "cymbal_hi": hex_rgb("#ffdf82"),
        "chrome": hex_rgb("#b4bac4"),
        "dust_col": np.array([1.00, 0.82, 0.46], F32),
        "caption_accent": (0.98, 0.78, 0.36),
        "wall_style": "slats",
        "accent_light": None,
        "exposure": 1.12,
        "vignette": 0.30,
    },
    "carnegie_stage": {
        "name": "Carnegie Spotlight",
        "wall_base": hex_rgb("#20060b"),
        "wall_slat": hex_rgb("#5c101e"),
        "wall_groove": hex_rgb("#110306"),
        "wall_trim": hex_rgb("#d6a648"),
        "floor_a": hex_rgb("#130e10"),
        "floor_b": hex_rgb("#0b080a"),
        "ceiling": hex_rgb("#050304"),
        "rug_col": hex_rgb("#1a0c10"),
        "rug_trim": hex_rgb("#cfa246"),
        "spot_col": np.array([1.34, 1.14, 0.74], F32),
        "beam_col": np.array([1.15, 0.96, 0.60], F32),
        "fill_col": np.array([0.62, 0.22, 0.20], F32),
        "rim_col": np.array([1.05, 0.86, 0.48], F32),
        "amb_sky": np.array([0.17, 0.12, 0.10], F32),
        "amb_gnd": np.array([0.08, 0.04, 0.04], F32),
        "drum_shell": hex_rgb("#7e2816"),
        "drum_shell_hi": hex_rgb("#c44a24"),
        "drum_head": hex_rgb("#f5ebd6"),
        "cymbal": hex_rgb("#e8bd56"),
        "cymbal_hi": hex_rgb("#fff0a8"),
        "chrome": hex_rgb("#ccd4de"),
        "dust_col": np.array([1.05, 0.92, 0.62], F32),
        "caption_accent": (1.00, 0.88, 0.52),
        "wall_style": "curtains",
        "accent_light": np.array([0.82, 0.18, 0.24], F32),
        "exposure": 1.15,
        "vignette": 0.34,
    },
    "midnight_practice": {
        "name": "3 AM Shed · Neon",
        "wall_base": hex_rgb("#091022"),
        "wall_slat": hex_rgb("#172440"),
        "wall_groove": hex_rgb("#050812"),
        "wall_trim": hex_rgb("#26b8d8"),
        "floor_a": hex_rgb("#0c1220"),
        "floor_b": hex_rgb("#080c16"),
        "ceiling": hex_rgb("#04060d"),
        "rug_col": hex_rgb("#161a2c"),
        "rug_trim": hex_rgb("#2688a6"),
        "spot_col": np.array([1.22, 0.84, 0.40], F32),
        "beam_col": np.array([0.98, 0.68, 0.30], F32),
        "fill_col": np.array([0.36, 0.46, 0.62], F32),
        "rim_col": np.array([0.24, 0.82, 1.00], F32),
        "amb_sky": np.array([0.08, 0.14, 0.26], F32),
        "amb_gnd": np.array([0.04, 0.06, 0.12], F32),
        "drum_shell": hex_rgb("#244c68"),
        "drum_shell_hi": hex_rgb("#3c7ea6"),
        "drum_head": hex_rgb("#eae6dc"),
        "cymbal": hex_rgb("#d6ad4e"),
        "cymbal_hi": hex_rgb("#ffe28c"),
        "chrome": hex_rgb("#b8c8dc"),
        "dust_col": np.array([0.76, 0.90, 1.00], F32),
        "caption_accent": (0.36, 0.90, 1.00),
        "wall_style": "acoustic",
        "accent_light": np.array([0.22, 0.86, 1.00], F32),
        "exposure": 1.14,
        "vignette": 0.28,
    },
}

# Stage & drum kit placement constants
KIT_ORIGIN = np.array([-0.50, 0.0, -0.26], F32)
KIT_YAW = 0.20  # angled subtly toward Gemma-chan on stage right

# Studio architectural planes
ROOM_BACK_Z = -3.45
ROOM_LEFT_X = -4.55
ROOM_RIGHT_X = 4.55
ROOM_CEIL_Y = 4.25
SPOT_ORIGIN = np.array([-0.22, 3.62, -0.36], F32)
SPOT_TARGET = np.array([-0.22, 0.0, -0.42], F32)

# Static prop coordinates
STAND_POS = np.array([-1.84, 0.0, 0.34], F32)
STAND_YAW = 0.48
CHAIR_REST_POS = np.array([2.25, 0.0, -0.62], F32)
CHAIR_REST_YAW = -0.66
STOOL_POS = np.array([2.42, 0.0, -1.78], F32)


# -----------------------------------------------------------------------------
# Rotation & Geometry Builders
# -----------------------------------------------------------------------------
def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], F32)


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], F32)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], F32)


def rot_euler(yaw: float, pitch: float, roll: float) -> np.ndarray:
    return (rot_y(yaw) @ rot_x(pitch) @ rot_z(roll)).astype(F32)


def kit_to_world(local_pt) -> np.ndarray:
    R = rot_y(KIT_YAW)
    return (KIT_ORIGIN + R @ v3(local_pt)).astype(F32)


def build_cylinder_mesh(
    radius: float,
    height: float,
    n_seg: int = 14,
    axis: str = "y",
    cap_top: bool = True,
    cap_bot: bool = True,
    shell_col=(0.6, 0.2, 0.2),
    top_col=(0.94, 0.90, 0.80),
    bot_col=(0.82, 0.78, 0.68),
    rim_col=(0.75, 0.78, 0.84),
    shell_mat: int = MAT_WOOD,
    head_mat: int = MAT_TERRAIN,
    rim_mat: int = MAT_METAL,
    add_rims: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp CCW-outward cylinder mesh centered at origin with optional chrome hoops."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=F32)
    ca = np.cos(ang)
    sa = np.sin(ang)
    hy = F32(height * 0.5)
    r = F32(radius)

    verts: list[list[float]] = []
    tris: list[list[int]] = []
    cols: list[np.ndarray] = []
    mats: list[int] = []

    sc = v3(shell_col)
    tc = v3(top_col)
    bc = v3(bot_col)
    rc = v3(rim_col)

    def _pt(u: float, v_ax: float, w: float) -> list[float]:
        if axis == "z":
            return [u, w, v_ax]
        return [u, v_ax, w]

    # Side shell vertices: ring 0 (bottom) and ring 1 (top)
    b0 = len(verts)
    for i in range(n_seg):
        verts.append(_pt(float(ca[i] * r), float(-hy), float(sa[i] * r)))
    t0 = len(verts)
    for i in range(n_seg):
        verts.append(_pt(float(ca[i] * r), float(hy), float(sa[i] * r)))

    for i in range(n_seg):
        j = (i + 1) % n_seg
        # Outward CCW for y-up: (b_i, t_i, t_j) if angle goes +x -> +z (clockwise from +y)
        # Check cross product: for ca=cos, sa=sin: i=0 (r, -hy, 0), j=1 (r*c, -hy, r*s)
        # (t_i - b_i) = (0, 2hy, 0); (b_j - b_i) = (0, 0, +ds) -> cross((0,1,0), (0,0,1)) = (+1, 0, 0) outward!
        if axis == "z":
            tris.append([b0 + i, b0 + j, t0 + j])
            tris.append([b0 + i, t0 + j, t0 + i])
        else:
            tris.append([b0 + i, t0 + i, t0 + j])
            tris.append([b0 + i, t0 + j, b0 + j])
        # Subtle vertical lug/sheen variation around shell
        shade = F32(0.92 + 0.14 * (1 if i % 2 == 0 else 0))
        cols.append(sc * shade)
        cols.append(sc * shade)
        mats.append(shell_mat)
        mats.append(shell_mat)

    if add_rims:
        rr = F32(radius * 1.045)
        rh = F32(min(height * 0.14, 0.032))
        for sign in (-1.0, 1.0):
            y_lo = float(sign * hy - (rh if sign > 0 else 0.0))
            y_hi = float(sign * hy + (0.0 if sign > 0 else rh))
            if sign > 0:
                y_hi = float(hy + rh * 0.35)
                y_lo = float(hy - rh * 0.85)
            else:
                y_lo = float(-hy - rh * 0.35)
                y_hi = float(-hy + rh * 0.85)
            rb0 = len(verts)
            for i in range(n_seg):
                verts.append(_pt(float(ca[i] * rr), y_lo, float(sa[i] * rr)))
            rt0 = len(verts)
            for i in range(n_seg):
                verts.append(_pt(float(ca[i] * rr), y_hi, float(sa[i] * rr)))
            for i in range(n_seg):
                j = (i + 1) % n_seg
                if axis == "z":
                    tris.append([rb0 + i, rb0 + j, rt0 + j])
                    tris.append([rb0 + i, rt0 + j, rt0 + i])
                else:
                    tris.append([rb0 + i, rt0 + i, rt0 + j])
                    tris.append([rb0 + i, rt0 + j, rb0 + j])
                cols.append(rc)
                cols.append(rc)
                mats.append(rim_mat)
                mats.append(rim_mat)

    if cap_top:
        ct = len(verts)
        verts.append(_pt(0.0, float(hy + 0.004), 0.0))
        for i in range(n_seg):
            j = (i + 1) % n_seg
            if axis == "z":
                tris.append([ct, t0 + i, t0 + j])
            else:
                tris.append([ct, t0 + j, t0 + i])
            cols.append(tc)
            mats.append(head_mat)

    if cap_bot:
        cb = len(verts)
        verts.append(_pt(0.0, float(-hy - 0.004), 0.0))
        for i in range(n_seg):
            j = (i + 1) % n_seg
            if axis == "z":
                tris.append([cb, b0 + j, b0 + i])
            else:
                tris.append([cb, b0 + i, b0 + j])
            cols.append(bc)
            mats.append(head_mat)

    return (
        np.asarray(verts, F32),
        np.asarray(tris, I32),
        np.asarray(cols, F32),
        np.asarray(mats, U8),
    )


def build_cymbal_mesh(
    radius: float,
    n_seg: int = 14,
    bow_col=(0.86, 0.68, 0.28),
    bell_col=(1.00, 0.86, 0.46),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a shallow conical brass cymbal with raised central bell dome (local Y-up)."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=F32)
    ca, sa = np.cos(ang), np.sin(ang)
    r_bell = float(radius * 0.26)
    r_mid = float(radius * 0.64)
    r_out = float(radius)

    verts: list[list[float]] = [[0.0, 0.044, 0.0]]  # 0: bell apex
    # Ring 1: bell skirt
    r1 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_bell), 0.018, float(sa[i] * r_bell)])
    # Ring 2: mid bow
    r2 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_mid), 0.006, float(sa[i] * r_mid)])
    # Ring 3: outer edge
    r3 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_out), -0.014, float(sa[i] * r_out)])

    tris: list[list[int]] = []
    cols: list[np.ndarray] = []
    mats: list[int] = []
    bc = v3(bow_col)
    bl = v3(bell_col)

    for i in range(n_seg):
        j = (i + 1) % n_seg
        # Bell cap
        tris.append([0, r1 + j, r1 + i])
        cols.append(bl)
        mats.append(MAT_METAL)
        # Inner bow
        tris.append([r1 + i, r1 + j, r2 + j])
        tris.append([r1 + i, r2 + j, r2 + i])
        sh = F32(0.92 + 0.14 * math.sin(i * 1.3))
        cols.append(bc * sh)
        cols.append(bc * sh)
        mats.append(MAT_METAL)
        mats.append(MAT_METAL)
        # Outer bow
        tris.append([r2 + i, r2 + j, r3 + j])
        tris.append([r2 + i, r3 + j, r3 + i])
        sh2 = F32(0.84 + 0.16 * math.cos(i * 1.7))
        cols.append(bc * sh2)
        cols.append(bc * sh2)
        mats.append(MAT_METAL)
        mats.append(MAT_METAL)

    return (
        np.asarray(verts, F32),
        np.asarray(tris, I32),
        np.asarray(cols, F32),
        np.asarray(mats, U8),
    )


def build_box_mesh(
    hx: float,
    hy: float,
    hz: float,
    color=(0.3, 0.3, 0.35),
    mat_id: int = MAT_METAL,
    top_col=None,
    front_col=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CCW outward box centered at origin."""
    verts = np.array(
        [
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
        ],
        F32,
    )
    tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],   # +Z front
            [5, 4, 7], [5, 7, 6],   # -Z back
            [4, 0, 3], [4, 3, 7],   # -X left
            [1, 5, 6], [1, 6, 2],   # +X right
            [3, 2, 6], [3, 6, 7],   # +Y top
            [4, 5, 1], [4, 1, 0],   # -Y bottom
        ],
        I32,
    )
    c = v3(color)
    tc = v3(top_col) if top_col is not None else c * F32(1.12)
    fc = v3(front_col) if front_col is not None else c * F32(1.04)
    face_cols = [fc, c * F32(0.86), c * F32(0.92), c * F32(0.92), tc, c * F32(0.75)]
    cols = np.repeat(np.asarray(face_cols, F32), 2, axis=0)
    mats = np.full(len(tris), int(mat_id), U8)
    return verts, tris, cols, mats


def build_metronome_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classic pyramid walnut-and-brass mechanical metronome (base y=0, height=0.42)."""
    bw, bd = 0.12, 0.10
    tw, td = 0.045, 0.042
    h = 0.42
    verts = np.array(
        [
            [-bw, 0.0, bd],     # 0 front-left bot
            [bw, 0.0, bd],      # 1 front-right bot
            [tw, h, td],        # 2 front-right top
            [-tw, h, td],       # 3 front-left top
            [-bw, 0.0, -bd],    # 4 back-left bot
            [bw, 0.0, -bd],     # 5 back-right bot
            [tw, h, -td],       # 6 back-right top
            [-tw, h, -td],      # 7 back-left top
            # Recessed gleaming brass tempo face plate on +Z face
            [-0.056, 0.06, bd + 0.004],
            [0.056, 0.06, bd + 0.004],
            [0.028, h - 0.04, td + 0.008],
            [-0.028, h - 0.04, td + 0.008],
        ],
        F32,
    )
    tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],      # front walnut
            [5, 4, 7], [5, 7, 6],      # back walnut
            [4, 0, 3], [4, 3, 7],      # left walnut
            [1, 5, 6], [1, 6, 2],      # right walnut
            [3, 2, 6], [3, 6, 7],      # top cap
            [8, 9, 10], [8, 10, 11],   # brass scale plate
        ],
        I32,
    )
    walnut = hex_rgb("#4a2512")
    walnut_d = hex_rgb("#2e160a")
    walnut_hi = hex_rgb("#68361c")
    brass = hex_rgb("#e8bd58")
    cols = np.array(
        [
            walnut_hi, walnut_hi,
            walnut_d, walnut_d,
            walnut, walnut,
            walnut, walnut,
            walnut_hi, walnut_hi,
            brass, brass,
        ],
        F32,
    )
    mats = np.array(
        [MAT_WOOD] * 10 + [MAT_METAL, MAT_METAL],
        U8,
    )
    return verts, tris, cols, mats


# -----------------------------------------------------------------------------
# Analytic Rehearsal Studio Room Renderer (Ultra-fast, Chiaroscuro Reflections!)
# -----------------------------------------------------------------------------
def render_studio_room(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look: dict,
    t: float,
    spot_gain: float = 1.0,
    kick_env: float = 0.0,
    snare_env: float = 0.0,
    gemma_pos: np.ndarray | None = None,
    mode: str = "blocks",
) -> None:
    """Vectorized analytic ray-plane studio room (floor, back/side walls, ceiling, spotlight pool)."""
    fb.clear(look["ceiling"], mat=MAT_SKY)
    ux, uy, uz = cam.unnorm_rays()
    cx, cy, cz = float(cam.pos[0]), float(cam.pos[1]), float(cam.pos[2])

    spot_col = look["spot_col"] * F32(spot_gain)
    fill_col = look["fill_col"]
    wall_style = look["wall_style"]
    acc_col = look["accent_light"]

    # Helper to compute spotlight cone illumination at any world point (wx, wy, wz)
    sx0, sy0, sz0 = float(SPOT_ORIGIN[0]), float(SPOT_ORIGIN[1]), float(SPOT_ORIGIN[2])
    tx0, ty0, tz0 = float(SPOT_TARGET[0]), float(SPOT_TARGET[1]), float(SPOT_TARGET[2])
    sdx, sdy, sdz = tx0 - sx0, ty0 - sy0, tz0 - sz0
    slen = math.sqrt(sdx * sdx + sdy * sdy + sdz * sdz)
    sdx, sdy, sdz = sdx / slen, sdy / slen, sdz / slen

    def _spot_factor(wx: np.ndarray, wy: np.ndarray, wz: np.ndarray, cone_cos_in: float, cone_cos_out: float):
        vx = wx - F32(sx0)
        vy = wy - F32(sy0)
        vz = wz - F32(sz0)
        d2 = vx * vx + vy * vy + vz * vz
        inv_d = F32(1.0) / np.sqrt(np.maximum(d2, F32(0.05)))
        ca = (vx * F32(sdx) + vy * F32(sdy) + vz * F32(sdz)) * inv_d
        cone = np.clip((ca - F32(cone_cos_out)) / F32(max(cone_cos_in - cone_cos_out, 1e-4)), F32(0.0), F32(1.0))
        cone = cone * cone * (F32(3.0) - F32(2.0) * cone)
        att = F32(1.0) / (F32(1.0) + d2 * F32(0.055))
        return cone * att

    # --- 1. Studio Floor (y = 0) ---
    hit_f = uy < F32(-1e-4)
    if hit_f.any():
        tf = np.where(hit_f, F32(-cy) / np.minimum(uy, F32(-1e-4)), F32(1e9))
        wx = F32(cx) + tf * ux
        wz = F32(cz) + tf * uz
        in_f = (
            hit_f
            & (tf > F32(cam.near))
            & (tf < fb.zbuf)
            & (wx >= F32(ROOM_LEFT_X - 0.05))
            & (wx <= F32(ROOM_RIGHT_X + 0.05))
            & (wz >= F32(ROOM_BACK_Z - 0.05))
            & (wz <= F32(7.5))
        )
        if in_f.any():
            fy, fx = np.nonzero(in_f)
            px = wx[fy, fx]
            pz = wz[fy, fx]
            zt = tf[fy, fx]

            # Hardwood planks with subtle grain & plank seams
            plank_id = np.floor(px * F32(3.6))
            plank_u = np.abs(px * F32(3.6) - plank_id - F32(0.5))
            seam_x = (plank_u > F32(0.46)).astype(F32)
            plank_v = np.abs(((pz * F32(0.85) + plank_id * F32(0.37)) % F32(1.0)) - F32(0.5))
            seam_z = (plank_v > F32(0.485)).astype(F32)
            seam = np.maximum(seam_x, seam_z * F32(0.7))
            alt = ((plank_id.astype(I32) & 1) == 0).astype(F32)
            grain = F32(0.5) + F32(0.5) * np.sin(px * F32(17.0) + pz * F32(2.1) + plank_id * F32(1.9))
            base = look["floor_a"] * alt[:, None] + look["floor_b"] * (F32(1.0) - alt)[:, None]
            base = base * (F32(0.88) + F32(0.20) * grain[:, None]) * (F32(1.0) - F32(0.42) * seam[:, None])

            # Circular studio drum rug beneath Claude & kit!
            dr_x = px - F32(KIT_ORIGIN[0])
            dr_z = pz - F32(KIT_ORIGIN[2] - 0.22)
            rug_r = np.hypot(dr_x, dr_z)
            in_rug = rug_r < F32(1.36)
            if in_rug.any():
                rug_border = in_rug & (rug_r > F32(1.25)) & (rug_r < F32(1.33))
                weave = F32(0.88) + F32(0.16) * np.sin(px * F32(22.0)) * np.cos(pz * F32(22.0))
                rc = look["rug_col"] * weave[:, None]
                base = np.where(in_rug[:, None], rc, base)
                base = np.where(rug_border[:, None], look["rug_trim"] * F32(0.58), base)

            # Main dramatic overhead spotlight pool + soft secondary pool on Gemma!
            sp = _spot_factor(px, np.zeros_like(px), pz, cone_cos_in=0.87, cone_cos_out=0.66)
            # Crisp bright center pool + warm floor gloss reflection under the lamp
            d_spot = np.hypot(px - F32(SPOT_TARGET[0]), pz - F32(SPOT_TARGET[2]))
            pool = np.exp(-d_spot * d_spot * F32(0.32)) * F32(0.75 + 0.14 * kick_env + 0.10 * snare_env)

            # Soft contact shadow under the drum kit and under Gemma-chan
            d_kit = np.hypot((px - F32(KIT_ORIGIN[0])) * F32(0.92), (pz - F32(KIT_ORIGIN[2] - 0.15)) * F32(1.05))
            ao = F32(1.0) - F32(0.46) * np.exp(-d_kit * d_kit * F32(1.85))
            if gemma_pos is not None:
                dg = np.hypot(px - F32(gemma_pos[0]), pz - F32(gemma_pos[2]))
                ao = ao * (F32(1.0) - F32(0.42) * np.exp(-dg * dg * F32(6.5)))

            # Glossy hardwood reflection streak of the overhead spot + brass cymbals
            gloss = (F32(1.0) - in_rug.astype(F32) * F32(0.85)) * np.exp(-d_spot * d_spot * F32(0.55)) * F32(0.36)
            lit = base * (look["amb_gnd"] * F32(2.2) + spot_col * (sp[:, None] * F32(2.8) + pool[:, None] * F32(1.1)))
            lit = lit + spot_col * (gloss[:, None] * (F32(1.0) - F32(0.5) * seam[:, None]))

            # Subtle stage-right accent spill (Carnegie footlight crimson or Midnight neon cyan)
            if acc_col is not None:
                if wall_style == "acoustic":
                    d_acc = np.hypot(px - F32(2.3), pz - F32(-2.2))
                    spill = np.exp(-d_acc * d_acc * F32(0.28)) * F32(0.28)
                else:
                    spill = np.exp(-np.square(pz - F32(1.8)) * F32(0.45)) * F32(0.14)
                lit = lit + acc_col * spill[:, None]

            lit = lit * ao[:, None]
            # Depth distance darkening into room corners
            edge_fade = np.clip(F32(1.0) - (px * px * F32(0.025) + np.maximum(-pz - F32(1.0), F32(0.0)) * F32(0.12)), F32(0.22), F32(1.0))
            lit = lit * edge_fade[:, None]

            fb.rgb[fy, fx] = lit
            fb.zbuf[fy, fx] = zt
            fb.matbuf[fy, fx] = np.where(in_rug, U8(MAT_TERRAIN), U8(MAT_ROAD))

    # --- 2. Back Wall (z = ROOM_BACK_Z) ---
    hit_b = uz < F32(-1e-4)
    if hit_b.any():
        tb = np.where(hit_b, F32(ROOM_BACK_Z - cz) / np.minimum(uz, F32(-1e-4)), F32(1e9))
        wx = F32(cx) + tb * ux
        wy = F32(cy) + tb * uy
        in_b = (
            hit_b
            & (tb > F32(cam.near))
            & (tb < fb.zbuf)
            & (wy >= F32(-0.02))
            & (wy <= F32(ROOM_CEIL_Y + 0.05))
            & (wx >= F32(ROOM_LEFT_X - 0.05))
            & (wx <= F32(ROOM_RIGHT_X + 0.05))
        )
        if in_b.any():
            by, bx = np.nonzero(in_b)
            px = wx[by, bx]
            py = wy[by, bx]
            zb = tb[by, bx]
            _shade_wall_pixels(
                fb, by, bx, zb, px, py, np.full_like(px, F32(ROOM_BACK_Z)),
                coord_u=px, look=look, spot_col=spot_col, fill_col=fill_col,
                spot_fn=_spot_factor, is_back=True, t=t,
            )

    # --- 3. Left & Right Side Walls (x = ROOM_LEFT_X, ROOM_RIGHT_X) ---
    for wall_x, sign in ((ROOM_LEFT_X, -1.0), (ROOM_RIGHT_X, 1.0)):
        hit_s = (ux < F32(-1e-4)) if sign < 0 else (ux > F32(1e-4))
        if not hit_s.any():
            continue
        denom = np.minimum(ux, F32(-1e-4)) if sign < 0 else np.maximum(ux, F32(1e-4))
        ts = np.where(hit_s, F32(wall_x - cx) / denom, F32(1e9))
        wy = F32(cy) + ts * uy
        wz = F32(cz) + ts * uz
        in_s = (
            hit_s
            & (ts > F32(cam.near))
            & (ts < fb.zbuf)
            & (wy >= F32(-0.02))
            & (wy <= F32(ROOM_CEIL_Y + 0.05))
            & (wz >= F32(ROOM_BACK_Z - 0.05))
            & (wz <= F32(6.5))
        )
        if in_s.any():
            sy_i, sx_i = np.nonzero(in_s)
            py = wy[sy_i, sx_i]
            pz = wz[sy_i, sx_i]
            zs = ts[sy_i, sx_i]
            _shade_wall_pixels(
                fb, sy_i, sx_i, zs, np.full_like(py, F32(wall_x)), py, pz,
                coord_u=pz, look=look, spot_col=spot_col, fill_col=fill_col,
                spot_fn=_spot_factor, is_back=False, t=t,
            )

    # --- 4. Dark Ceiling (y = ROOM_CEIL_Y) ---
    hit_c = uy > F32(1e-4)
    if hit_c.any():
        tc = np.where(hit_c, F32(ROOM_CEIL_Y - cy) / np.maximum(uy, F32(1e-4)), F32(1e9))
        in_c = hit_c & (tc > F32(cam.near)) & (tc < fb.zbuf)
        if in_c.any():
            cy_i, cx_i = np.nonzero(in_c)
            px = F32(cx) + tc[cy_i, cx_i] * ux[cy_i, cx_i]
            pz = F32(cz) + tc[cy_i, cx_i] * uz[cy_i, cx_i]
            d_lamp = np.hypot(px - F32(SPOT_ORIGIN[0]), pz - F32(SPOT_ORIGIN[2]))
            glow = np.exp(-d_lamp * d_lamp * F32(0.85)) * F32(0.28)
            fb.rgb[cy_i, cx_i] = look["ceiling"] + spot_col * glow[:, None]
            fb.zbuf[cy_i, cx_i] = tc[cy_i, cx_i]
            fb.matbuf[cy_i, cx_i] = U8(MAT_SKY)


def _shade_wall_pixels(
    fb: FrameBuffer3D,
    iy: np.ndarray,
    ix: np.ndarray,
    z: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    wz: np.ndarray,
    coord_u: np.ndarray,
    look: dict,
    spot_col: np.ndarray,
    fill_col: np.ndarray,
    spot_fn,
    is_back: bool,
    t: float,
) -> None:
    """Shade back or side studio walls with slats, pleated velvet curtains, or midnight acoustic panels."""
    style = look["wall_style"]
    wb = look["wall_base"]
    ws = look["wall_slat"]
    wg = look["wall_groove"]
    wt = look["wall_trim"]

    if style == "slats":
        # Iconic Shaffer Conservatory vertical wooden acoustic slats + brass wainscoting rails!
        slat_p = (coord_u * F32(5.4)) % F32(1.0)
        is_groove = (slat_p < F32(0.24)) | (slat_p > F32(0.92))
        slat_round = np.sin(np.clip((slat_p - F32(0.24)) / F32(0.68), F32(0.0), F32(1.0)) * F32(math.pi))
        albedo = np.where(
            is_groove[:, None],
            wg[None, :],
            wb[None, :] * (F32(0.60) + F32(0.40) * slat_round[:, None]) + ws[None, :] * (F32(0.75) * slat_round[:, None]),
        )
        # Lower mahogany baseboard & mid-height brass acoustic trim rail
        baseboard = wy < F32(0.55)
        rail = (np.abs(wy - F32(0.56)) < F32(0.045)) | (np.abs(wy - F32(2.72)) < F32(0.04))
        albedo = np.where(baseboard[:, None], wb * F32(0.85), albedo)
        albedo = np.where(rail[:, None], wt * F32(0.88), albedo)
        mat = np.where(rail, U8(MAT_METAL), U8(MAT_WOOD))

    elif style == "curtains":
        # Lush Carnegie Hall pleated deep crimson velvet stage drapes + golden cornice!
        fold_a = coord_u * F32(4.2) + F32(0.18) * np.sin(coord_u * F32(1.3) + wy * F32(0.4))
        pleat = F32(0.5) + F32(0.5) * np.sin(fold_a * F32(math.pi))
        velvet_sheen = np.power(pleat, F32(2.4))
        albedo = (
            wg[None, :] * (F32(1.0) - pleat[:, None])
            + ws[None, :] * (F32(0.55) * pleat[:, None] + F32(0.65) * velvet_sheen[:, None])
        )
        # Golden valance trim near top & baseboard molding
        valance = (wy > F32(3.45)) & (wy < F32(3.62))
        trim_low = wy < F32(0.24)
        albedo = np.where(valance[:, None], wt * (F32(0.75) + F32(0.35) * pleat[:, None]), albedo)
        albedo = np.where(trim_low[:, None], wb * F32(0.65), albedo)
        mat = np.where(valance, U8(MAT_METAL), U8(MAT_TERRAIN))

    else:
        # 3 AM Midnight Practice Shed: dark acoustic pyramid foam tiles + compact glowing BPM wall panel!
        tile_u = np.abs(((coord_u * F32(2.2)) % F32(1.0)) - F32(0.5)) * F32(2.0)
        tile_v = np.abs(((wy * F32(2.2)) % F32(1.0)) - F32(0.5)) * F32(2.0)
        pyr = F32(1.0) - np.maximum(tile_u, tile_v)
        albedo = wg[None, :] * (F32(1.0) - pyr[:, None]) + ws[None, :] * (F32(0.35) + F32(0.75) * pyr[:, None])
        # Subtle dark wainscot trim + compact illuminated studio tempo/acoustic wall strip on upper left & right
        baseboard = wy < F32(0.45)
        albedo = np.where(baseboard[:, None], wb * F32(0.78), albedo)
        # Compact framed glowing studio accent panels on upper left/right back wall (avoids full-width flat bar)
        panel_l = is_back & (wx > F32(-2.65)) & (wx < F32(-1.65)) & (wy > F32(2.15)) & (wy < F32(2.55))
        panel_r = is_back & (wx > F32(1.65)) & (wx < F32(2.65)) & (wy > F32(2.15)) & (wy < F32(2.55))
        in_pan = panel_l | panel_r
        in_border = in_pan & (
            (wy < F32(2.21)) | (wy > F32(2.49))
            | ((wx > F32(-2.65)) & (wx < F32(-2.59))) | ((wx > F32(-1.71)) & (wx < F32(-1.65)))
            | ((wx > F32(1.65)) & (wx < F32(1.71))) | ((wx > F32(2.59)) & (wx < F32(2.65)))
        )
        albedo = np.where(in_pan[:, None], hex_rgb("#081426"), albedo)
        albedo = np.where(in_border[:, None], wt * F32(0.95), albedo)
        mat = np.where(in_border, U8(MAT_GLOW), U8(MAT_WOOD))

    # Dramatic chiaroscuro wall lighting: warm halo behind the drum kit + deep dark corners!
    sp = spot_fn(wx, wy, wz, cone_cos_in=0.72, cone_cos_out=0.35)
    # Soft backlit amber wall aura directly behind Claude & Gemma
    d_halo = np.hypot((wx - F32(-0.15)) * F32(0.55), (wy - F32(1.55)) * F32(0.68))
    wall_halo = np.exp(-d_halo * d_halo * F32(0.45)) * F32(0.85 if is_back else 0.35)

    lit = albedo * (look["amb_sky"] * F32(1.15) + spot_col * (sp[:, None] * F32(0.95) + wall_halo[:, None] * F32(1.45)) + fill_col * F32(0.28))

    # Glowing wall sconce / studio panel emissive pop
    if style == "acoustic" and is_back:
        pulse = F32(0.82 + 0.18 * math.sin(t * 2.4))
        for px_c in (-2.15, 2.15):
            dp = np.hypot((wx - F32(px_c)) * F32(1.05), (wy - F32(2.35)) * F32(1.6))
            p_glow = np.exp(-dp * dp * F32(2.8)) * F32(0.36) * pulse
            lit = lit + look["wall_trim"] * p_glow[:, None]
        # Glowing cyan/amber interior beat bars inside the studio tempo frames
        bar_l = (wx > F32(-2.52)) & (wx < F32(-1.78)) & (np.abs(wy - F32(2.35)) < F32(0.045))
        bar_r = (wx > F32(1.78)) & (wx < F32(2.52)) & (np.abs(wy - F32(2.35)) < F32(0.045))
        bars = bar_l | bar_r
        if bars.any():
            lit[bars] += look["wall_trim"] * F32(0.75) * pulse
    elif style == "slats" and is_back:
        # Pair of faint warm brass wall sconces high on the left & right studio panels
        for sx_sc in (-2.75, 2.75):
            ds = np.hypot((wx - F32(sx_sc)) * F32(1.1), (wy - F32(2.45)) * F32(0.85))
            sc_glow = np.exp(-ds * ds * F32(2.6)) * F32(0.32)
            lit = lit + spot_col * sc_glow[:, None]

    # Deep corner shadow vignette (height + horizontal edge falloff)
    corner = np.clip(F32(1.0) - np.square(wx * F32(0.18)) - np.square((wy - F32(1.4)) * F32(0.19)), F32(0.18), F32(1.0))
    lit = lit * corner[:, None]

    fb.rgb[iy, ix] = lit
    fb.zbuf[iy, ix] = z
    fb.matbuf[iy, ix] = mat


# -----------------------------------------------------------------------------
# Full 3D Acoustic Drum Kit (Audio-Reactive Flex, Wobble, Glints & Hit Targets)
# -----------------------------------------------------------------------------
class DrumKit3D:
    """Precomputed 3D acoustic drum kit with live audio-driven deformation & wobble."""

    def __init__(self) -> None:
        self.R_kit = rot_y(KIT_YAW)
        self.origin = KIT_ORIGIN.copy()

        # Precompute canonical local-space drum meshes per variant palette (tiny: ~50 KB total)
        self._meshes: dict[str, dict] = {}
        for key, look in LOOKS.items():
            sh = look["drum_shell"]
            hd = look["drum_head"]
            ch = look["chrome"]
            cy = look["cymbal"]
            cy_hi = look["cymbal_hi"]
            self._meshes[key] = {
                "kick": build_cylinder_mesh(
                    0.37, 0.44, n_seg=16, axis="z",
                    shell_col=sh, top_col=hd, bot_col=hd * F32(0.82), rim_col=ch,
                    shell_mat=MAT_WOOD, head_mat=MAT_TERRAIN, rim_mat=MAT_METAL,
                ),
                "snare": build_cylinder_mesh(
                    0.195, 0.145, n_seg=14, axis="y",
                    shell_col=ch * F32(0.95), top_col=hd * F32(1.04), bot_col=ch * F32(0.70), rim_col=ch * F32(1.10),
                    shell_mat=MAT_METAL, head_mat=MAT_TERRAIN, rim_mat=MAT_METAL,
                ),
                "tom_hi": build_cylinder_mesh(
                    0.15, 0.17, n_seg=12, axis="y",
                    shell_col=sh * F32(1.05), top_col=hd, bot_col=hd * F32(0.75), rim_col=ch,
                    shell_mat=MAT_WOOD, head_mat=MAT_TERRAIN, rim_mat=MAT_METAL,
                ),
                "tom_mid": build_cylinder_mesh(
                    0.165, 0.19, n_seg=12, axis="y",
                    shell_col=sh, top_col=hd, bot_col=hd * F32(0.75), rim_col=ch,
                    shell_mat=MAT_WOOD, head_mat=MAT_TERRAIN, rim_mat=MAT_METAL,
                ),
                "tom_floor": build_cylinder_mesh(
                    0.22, 0.36, n_seg=14, axis="y",
                    shell_col=sh * F32(0.94), top_col=hd, bot_col=hd * F32(0.70), rim_col=ch,
                    shell_mat=MAT_WOOD, head_mat=MAT_TERRAIN, rim_mat=MAT_METAL,
                ),
                "throne_seat": build_cylinder_mesh(
                    0.19, 0.085, n_seg=12, axis="y",
                    shell_col=hex_rgb("#1c191d"), top_col=hex_rgb("#262228"), bot_col=hex_rgb("#121014"),
                    rim_col=ch * F32(0.6), add_rims=False, shell_mat=MAT_TERRAIN, head_mat=MAT_TERRAIN,
                ),
                "hihat": build_cymbal_mesh(0.205, n_seg=12, bow_col=cy, bell_col=cy_hi),
                "crash": build_cymbal_mesh(0.285, n_seg=14, bow_col=cy * F32(1.04), bell_col=cy_hi),
                "ride": build_cymbal_mesh(0.31, n_seg=14, bow_col=cy * F32(0.96), bell_col=cy_hi),
            }

        # Local positions of every drum/cymbal (kit-local: +Z audience, +X viewer-right)
        self.loc = {
            "throne": np.array([0.00, 0.49, -0.76], F32),
            "kick": np.array([0.00, 0.38, 0.06], F32),
            "snare": np.array([-0.42, 0.72, -0.26], F32),
            "tom_hi": np.array([-0.20, 0.90, -0.02], F32),
            "tom_mid": np.array([0.20, 0.87, 0.00], F32),
            "tom_floor": np.array([0.58, 0.54, -0.24], F32),
            "hihat": np.array([-0.79, 0.96, -0.22], F32),
            "crash": np.array([-0.70, 1.34, 0.08], F32),
            "ride": np.array([0.74, 1.18, -0.02], F32),
            "kick_pedal": np.array([0.00, 0.05, -0.28], F32),
            "hat_pedal": np.array([-0.72, 0.05, -0.34], F32),
        }

        # Precompute exact world-space strike targets for Claude's drumsticks!
        self.hit_targets = {
            "snare": self._to_w(self.loc["snare"] + np.array([0.00, 0.09, -0.01], F32)),
            "hihat": self._to_w(self.loc["hihat"] + np.array([0.06, 0.04, -0.02], F32)),
            "tom_hi": self._to_w(self.loc["tom_hi"] + np.array([0.00, 0.10, -0.03], F32)),
            "tom_mid": self._to_w(self.loc["tom_mid"] + np.array([0.00, 0.11, -0.03], F32)),
            "tom_floor": self._to_w(self.loc["tom_floor"] + np.array([-0.02, 0.20, -0.02], F32)),
            "crash": self._to_w(self.loc["crash"] + np.array([0.08, 0.02, -0.08], F32)),
            "ride": self._to_w(self.loc["ride"] + np.array([-0.08, 0.02, -0.07], F32)),
        }
        self.throne_world = self._to_w(np.array([0.0, 0.0, -0.76], F32))
        self.kick_pedal_world = self._to_w(self.loc["kick_pedal"])
        self.hat_pedal_world = self._to_w(self.loc["hat_pedal"])

        # Damped spring physics state for cymbals & drum bounce
        self.crash_wobble = 0.0
        self.crash_vel = 0.0
        self.crash_flash = 0.0
        self.ride_wobble = 0.0
        self.ride_vel = 0.0
        self.ride_flash = 0.0
        self.snare_flash = 0.0
        self.tom_flash = [0.0, 0.0, 0.0]  # hi, mid, floor
        self.hihat_shimmer = 0.0

    def _to_w(self, local_pt: np.ndarray) -> np.ndarray:
        return (self.origin + self.R_kit @ local_pt).astype(F32)

    def strike(self, piece: str, strength: float = 1.0) -> None:
        s = float(max(0.0, min(1.5, strength)))
        if piece == "crash":
            self.crash_vel += 5.5 * s
            self.crash_flash = max(self.crash_flash, min(1.0, 0.75 * s))
        elif piece == "ride":
            self.ride_vel += 4.2 * s
            self.ride_flash = max(self.ride_flash, min(1.0, 0.65 * s))
        elif piece == "snare":
            self.snare_flash = max(self.snare_flash, min(1.0, 0.90 * s))
        elif piece == "tom_hi":
            self.tom_flash[0] = max(self.tom_flash[0], min(1.0, 0.85 * s))
        elif piece == "tom_mid":
            self.tom_flash[1] = max(self.tom_flash[1], min(1.0, 0.85 * s))
        elif piece == "tom_floor":
            self.tom_flash[2] = max(self.tom_flash[2], min(1.0, 0.85 * s))
        elif piece == "hihat":
            self.hihat_shimmer = max(self.hihat_shimmer, min(1.0, 0.75 * s))

    def step(self, dt: float) -> None:
        dt_c = min(0.05, max(0.0, float(dt)))
        # Damped harmonic oscillators for crash & ride cymbal tilt!
        k_c, d_c = 52.0, 4.6
        self.crash_vel += (-k_c * self.crash_wobble - d_c * self.crash_vel) * dt_c
        self.crash_wobble = max(-0.42, min(0.42, self.crash_wobble + self.crash_vel * dt_c))

        k_r, d_r = 46.0, 5.2
        self.ride_vel += (-k_r * self.ride_wobble - d_r * self.ride_vel) * dt_c
        self.ride_wobble = max(-0.34, min(0.34, self.ride_wobble + self.ride_vel * dt_c))

        decay_fast = math.exp(-dt_c * 11.5)
        decay_med = math.exp(-dt_c * 7.2)
        self.crash_flash *= decay_med
        self.ride_flash *= decay_med
        self.snare_flash *= decay_fast
        self.hihat_shimmer *= decay_fast
        for i in range(3):
            self.tom_flash[i] *= decay_fast

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look_key: str,
        look: dict,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        point_lights: list,
        kick_env: float,
        snare_env: float,
        hat_env: float,
        t: float,
    ) -> None:
        m = self._meshes[look_key]
        R_k = self.R_kit
        ch = look["chrome"]
        ch_dark = ch * F32(0.55)
        amb_sky = look["amb_sky"]
        amb_gnd = look["amb_gnd"]

        def _xform_mesh(verts, local_pos, R_loc=None, scale_xyz=None):
            v = verts
            if scale_xyz is not None:
                v = v * np.asarray(scale_xyz, F32)[None, :]
            if R_loc is not None:
                v = v @ R_loc.T
            v = (v + local_pos[None, :]) @ R_k.T + self.origin[None, :]
            return v.astype(F32)

        stand_lights = point_lights[:1]

        def _cap(p0_l, p1_l, rad, col=ch, r1=None):
            draw_capsule_3d(
                fb, cam, self._to_w(v3(p0_l)), self._to_w(v3(p1_l)), rad, col, r1=r1,
                mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
                amb_sky=amb_sky, amb_gnd=amb_gnd, point_lights=stand_lights, spec=0.45,
            )

        # --- 1. Chrome Stands, Legs, Pedals & Drum Throne ---
        # Drum throne base + post
        th_l = self.loc["throne"]
        _cap((th_l[0], 0.14, th_l[2]), (th_l[0], th_l[1] - 0.03, th_l[2]), 0.022, ch_dark)
        for a in (0.3, 2.4, 4.5):
            _cap((th_l[0], 0.16, th_l[2]), (th_l[0] + math.cos(a) * 0.24, 0.02, th_l[2] + math.sin(a) * 0.24), 0.015, ch)
        v_th, t_th, c_th, m_th = m["throne_seat"]
        rasterize_triangles(
            fb, cam, _xform_mesh(v_th, th_l), t_th, c_th, mat_ids=m_th,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec_strength=0.18,
        )

        # Snare stand tripod
        sn_l = self.loc["snare"]
        _cap((sn_l[0], 0.12, sn_l[2]), (sn_l[0], sn_l[1] - 0.07, sn_l[2]), 0.018, ch)
        for a in (0.5, 2.6, 4.7):
            _cap((sn_l[0], 0.14, sn_l[2]), (sn_l[0] + math.cos(a) * 0.22, 0.015, sn_l[2] + math.sin(a) * 0.22), 0.013, ch_dark)

        # Floor tom 3 legs
        ft_l = self.loc["tom_floor"]
        for a in (0.3, 2.4, 4.5):
            lx = float(ft_l[0]) + math.cos(a) * 0.21
            lz = float(ft_l[2]) + math.sin(a) * 0.21
            _cap((lx, 0.01, lz), (lx, float(ft_l[1]) + 0.06, lz), 0.012, ch)

        # Hi-hat stand shaft + tripod + pedal
        hh_l = self.loc["hihat"]
        _cap((hh_l[0], 0.02, hh_l[2]), (hh_l[0], hh_l[1] + 0.13, hh_l[2]), 0.015, ch)
        for a in (0.8, 2.9, 5.0):
            _cap((hh_l[0], 0.14, hh_l[2]), (hh_l[0] + math.cos(a) * 0.22, 0.015, hh_l[2] + math.sin(a) * 0.22), 0.012, ch_dark)
        _cap((hh_l[0], 0.03, hh_l[2]), (self.loc["hat_pedal"][0], 0.05 + 0.03 * hat_env, self.loc["hat_pedal"][2]), 0.024, ch_dark)

        # Kick drum spurs + kick pedal + twin tom mounting post
        kk_l = self.loc["kick"]
        _cap((-0.28, 0.24, 0.14), (-0.42, 0.015, 0.24), 0.013, ch)
        _cap((0.28, 0.24, 0.14), (0.42, 0.015, 0.24), 0.013, ch)
        _cap((0.0, 0.72, 0.02), (0.0, 0.90, 0.00), 0.018, ch)
        _cap((0.0, 0.88, 0.00), (-0.18, 0.89, -0.02), 0.014, ch)
        _cap((0.0, 0.88, 0.00), (0.18, 0.86, 0.00), 0.014, ch)
        _cap((0.0, 0.03, -0.16), (0.0, 0.05 + 0.04 * kick_env, -0.34), 0.026, ch_dark)

        # Crash & Ride boom cymbal stands
        cr_l = self.loc["crash"]
        cr_base = (-0.90, 0.0, 0.14)
        _cap((cr_base[0], 0.12, cr_base[2]), (cr_base[0], 1.18, cr_base[2]), 0.016, ch)
        _cap((cr_base[0], 1.16, cr_base[2]), (float(cr_l[0]), float(cr_l[1]) - 0.02, float(cr_l[2])), 0.013, ch)
        for a in (0.4, 2.5, 4.6):
            _cap((cr_base[0], 0.14, cr_base[2]), (cr_base[0] + math.cos(a) * 0.24, 0.015, cr_base[2] + math.sin(a) * 0.24), 0.012, ch_dark)

        rd_l = self.loc["ride"]
        rd_base = (0.94, 0.0, 0.06)
        _cap((rd_base[0], 0.12, rd_base[2]), (rd_base[0], 1.04, rd_base[2]), 0.016, ch)
        _cap((rd_base[0], 1.02, rd_base[2]), (float(rd_l[0]), float(rd_l[1]) - 0.02, float(rd_l[2])), 0.013, ch)
        for a in (0.2, 2.3, 4.4):
            _cap((rd_base[0], 0.14, rd_base[2]), (rd_base[0] + math.cos(a) * 0.24, 0.015, rd_base[2] + math.sin(a) * 0.24), 0.012, ch_dark)

        # --- 2. Bass Kick Drum (Visibly flexing on kick_env!) ---
        vk, tk, ck, mk = m["kick"]
        k_flex = 1.0 + 0.085 * kick_env
        k_squash = 1.0 - 0.025 * kick_env
        vk_mod = vk.copy()
        # Bulge front resonant drumhead center forward on kick hit!
        front_c = vk_mod[:, 2] > F32(0.222)
        if front_c.any():
            vk_mod[front_c, 2] += F32(0.055 * kick_env)
        rasterize_triangles(
            fb, cam, _xform_mesh(vk_mod, kk_l, scale_xyz=(k_flex, k_flex, k_squash)), tk, ck, mat_ids=mk,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec_strength=0.44, spec_power=22.0,
            emissive=F32(0.07 * kick_env),
        )
        # Decorative gold center badge + dark resonant mic port on front kick drumhead
        front_z = float(kk_l[2]) + 0.226 + 0.045 * kick_env
        draw_ellipsoid_3d(
            fb, cam, self._to_w(v3(0.0, float(kk_l[1]) + 0.04, front_z)),
            (0.115 * k_flex, 0.115 * k_flex, 0.015), look["drum_shell_hi"], rot=R_k,
            mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
            amb_sky=amb_sky, amb_gnd=amb_gnd, point_lights=point_lights, spec=0.4,
            emissive=0.06 + 0.12 * kick_env,
        )
        draw_ellipsoid_3d(
            fb, cam, self._to_w(v3(0.0, float(kk_l[1]) + 0.04, front_z + 0.008)),
            (0.068 * k_flex, 0.068 * k_flex, 0.012), look["cymbal_hi"], rot=R_k,
            mat_id=MAT_GLOW, light_dir=light_dir, light_col=light_col,
            amb_sky=amb_sky, amb_gnd=amb_gnd, point_lights=point_lights, spec=0.7,
            emissive=0.14 + 0.22 * kick_env,
        )
        # Mic port cutout (lower-right of front head)
        draw_ellipsoid_3d(
            fb, cam, self._to_w(v3(0.14, float(kk_l[1]) - 0.12, front_z + 0.004)),
            (0.056, 0.056, 0.012), hex_rgb("#0c090a"), rot=R_k,
            mat_id=MAT_TERRAIN, light_dir=light_dir, light_col=light_col,
            amb_sky=amb_sky, amb_gnd=amb_gnd, point_lights=point_lights, spec=0.05,
        )

        # --- 3. Chrome Snare Drum (Vibrating + impact ring flash on snare_env!) ---
        vs, ts, cs, ms = m["snare"]
        sn_vib = 0.014 * snare_env * math.sin(t * 74.0)
        sn_pos = sn_l + np.array([0.0, -0.022 * snare_env + sn_vib, 0.0], F32)
        sn_em = F32(0.28 * max(self.snare_flash, snare_env * 0.7))
        rasterize_triangles(
            fb, cam, _xform_mesh(vs, sn_pos, R_loc=rot_x(-0.10)), ts, cs, mat_ids=ms,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec_strength=0.68, spec_power=18.0, emissive=sn_em,
        )

        # --- 4. Twin Rack Toms & Floor Tom (Bouncing & flashing on fills/slices!) ---
        tom_specs = (
            ("tom_hi", self.loc["tom_hi"], rot_euler(0.14, -0.26, -0.08), self.tom_flash[0]),
            ("tom_mid", self.loc["tom_mid"], rot_euler(-0.14, -0.24, 0.08), self.tom_flash[1]),
            ("tom_floor", self.loc["tom_floor"], rot_x(-0.06), self.tom_flash[2]),
        )
        for tname, tpos, trot, tfl in tom_specs:
            vt, tt, ct, mt = m[tname]
            tp = tpos + np.array([0.0, -0.020 * tfl, 0.0], F32)
            rasterize_triangles(
                fb, cam, _xform_mesh(vt, tp, R_loc=trot), tt, ct, mat_ids=mt,
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                point_lights=point_lights, spec_strength=0.46, spec_power=20.0,
                emissive=F32(0.24 * tfl),
            )

        # --- 5. Hi-Hat Twin Brass Cymbals (Opening/shimmering on hat_env!) ---
        vh, th_i, ch_c, mh = m["hihat"]
        hh_open = 0.008 + 0.042 * hat_env
        hh_jit = 0.03 * self.hihat_shimmer * math.sin(t * 58.0)
        # Bottom hat (inverted slightly)
        rasterize_triangles(
            fb, cam, _xform_mesh(vh, hh_l + np.array([0.0, -0.010, 0.0], F32), R_loc=rot_x(math.pi)),
            th_i, ch_c * F32(0.85), mat_ids=mh, cull_back=False,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec_strength=0.72, spec_power=14.0,
        )
        # Top hat (lifts & glints)
        rasterize_triangles(
            fb, cam, _xform_mesh(vh, hh_l + np.array([0.0, hh_open, 0.0], F32), R_loc=rot_z(hh_jit)),
            th_i, ch_c, mat_ids=mh, cull_back=False,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec_strength=0.86, spec_power=14.0,
            emissive=F32(0.30 * max(self.hihat_shimmer, hat_env * 0.55)),
        )

        # --- 6. Crash & Ride Brass Cymbals (Wobbling in 3D + golden specular glints!) ---
        vc, tc_i, cc, mc = m["crash"]
        R_cr = rot_euler(0.0, -0.14 + self.crash_wobble, 0.12 + 0.55 * self.crash_wobble)
        rasterize_triangles(
            fb, cam, _xform_mesh(vc, cr_l, R_loc=R_cr), tc_i, cc, mat_ids=mc, cull_back=False,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec_strength=0.95, spec_power=11.0,
            emissive=F32(0.11 + 0.45 * self.crash_flash),
        )

        vr, tr_i, cr_c, mr = m["ride"]
        R_rd = rot_euler(0.0, -0.15 + self.ride_wobble, -0.13 - 0.50 * self.ride_wobble)
        rasterize_triangles(
            fb, cam, _xform_mesh(vr, rd_l, R_loc=R_rd), tr_i, cr_c, mat_ids=mr, cull_back=False,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec_strength=0.92, spec_power=13.0,
            emissive=F32(0.08 + 0.38 * self.ride_flash),
        )

        # --- 7. Specular Impact Flashes (Snare shock ring & Cymbal glint splats!) ---
        st = fb.get_stamper()
        if self.snare_flash > 0.12:
            sn_w = self.hit_targets["snare"]
            sx, sy, sd, ok = cam.project(sn_w)
            if bool(ok):
                r_px = cam.pixel_radius(0.18 + 0.14 * (1.0 - self.snare_flash), sd)
                st.soft_splat(
                    fb, sx, sy, sd - F32(0.08), r_px,
                    np.array([1.15, 0.95, 0.62], F32) * F32(self.snare_flash * 0.72),
                    additive=True, mat_id=MAT_GLOW, depth_test=True,
                )
        for piece, fl in (("crash", self.crash_flash), ("ride", self.ride_flash), ("hihat", self.hihat_shimmer * 0.7)):
            if fl > 0.10:
                pw = self.hit_targets[piece]
                sx, sy, sd, ok = cam.project(pw)
                if bool(ok):
                    r_px = cam.pixel_radius(0.16 + 0.12 * fl, sd)
                    st.soft_splat(
                        fb, sx, sy, sd - F32(0.06), r_px,
                        look["cymbal_hi"] * F32(fl * 0.85),
                        additive=True, mat_id=MAT_GLOW, depth_test=True,
                    )


# -----------------------------------------------------------------------------
# Iconic Whiplash Studio Props (Music Stand, Folding Chair, Metronome, Lamp)
# -----------------------------------------------------------------------------
class StudioProps3D:
    """Sheet-music stand, folding metal chair, ticking metronome & overhead spotlight."""

    def __init__(self) -> None:
        self._metro_mesh = build_metronome_mesh()
        self._desk_mesh = build_box_mesh(0.26, 0.17, 0.012, hex_rgb("#1c1a1e"), MAT_METAL)
        self._page_mesh = build_box_mesh(0.105, 0.145, 0.004, hex_rgb("#f4ecd8"), MAT_TERRAIN)
        self._chair_seat = build_box_mesh(0.22, 0.016, 0.20, hex_rgb("#3c4452"), MAT_METAL)
        self._chair_back = build_box_mesh(0.21, 0.12, 0.014, hex_rgb("#485264"), MAT_METAL)
        self._lamp_can = build_cylinder_mesh(
            0.16, 0.34, n_seg=10, axis="y",
            shell_col=hex_rgb("#181920"), top_col=hex_rgb("#121318"), bot_col=hex_rgb("#ffe29a"),
            add_rims=False, shell_mat=MAT_METAL, head_mat=MAT_GLOW,
        )
        self._stool_top = build_cylinder_mesh(
            0.17, 0.045, n_seg=10, axis="y",
            shell_col=hex_rgb("#3e2212"), top_col=hex_rgb("#542f1a"), bot_col=hex_rgb("#26140a"),
            add_rims=False, shell_mat=MAT_WOOD, head_mat=MAT_WOOD,
        )

    def draw_overhead_rig(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        point_lights: list,
        spot_gain: float,
    ) -> None:
        """Ceiling truss bar + theatrical spotlight can + glowing lens."""
        truss_col = hex_rgb("#22252e")
        # Horizontal steel rigging pipe across top
        draw_capsule_3d(
            fb, cam, v3(-3.8, 3.78, -0.36), v3(3.8, 3.78, -0.36), 0.030, truss_col,
            mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
            amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=point_lights, spec=0.35,
        )
        # Hanging yoke & spotlight housing cylinder
        draw_capsule_3d(
            fb, cam, v3(SPOT_ORIGIN[0], 3.78, SPOT_ORIGIN[2]), v3(SPOT_ORIGIN[0], 3.62, SPOT_ORIGIN[2]),
            0.022, truss_col, mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
            amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=point_lights,
        )
        vl, tl, cl, ml = self._lamp_can
        em = np.zeros((len(tl), 3), F32)
        em[ml == U8(MAT_GLOW)] = look["spot_col"] * F32(1.15 * spot_gain)
        rasterize_triangles(
            fb, cam, vl + SPOT_ORIGIN[None, :], tl, cl, mat_ids=ml,
            light_dir=light_dir, light_col=light_col, amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
            point_lights=point_lights, emissive=em, spec_strength=0.40,
        )
        # Bright glowing lens halo splat
        lens_pos = SPOT_ORIGIN + np.array([0.0, -0.18, 0.0], F32)
        sx, sy, sd, ok = cam.project(lens_pos)
        if bool(ok):
            fb.get_stamper().soft_splat(
                fb, sx, sy, sd - F32(0.05),
                cam.pixel_radius(0.28, sd),
                look["spot_col"] * F32(0.95 * spot_gain),
                additive=True, mat_id=MAT_GLOW, depth_test=True,
            )

    def draw_music_stand(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        point_lights: list,
        flutter: float = 0.0,
    ) -> None:
        """Brass/black sheet-music stand with twin crisp ivory score pages."""
        p = STAND_POS
        sx_c, _, sd_c, ok_c = cam.project(p + np.array([0.0, 0.75, 0.0], F32))
        if not bool(ok_c) or float(sx_c) < -fb.W * 0.35 or float(sx_c) > fb.W * 1.35:
            return
        R = rot_y(STAND_YAW)
        stand_c = hex_rgb("#26242a")
        brass_c = look["wall_trim"]
        s_lights = point_lights[:1]

        def _w(lx, ly, lz):
            return p + R @ np.array([lx, ly, lz], F32)

        # Tripod feet + vertical shaft
        draw_capsule_3d(
            fb, cam, _w(0.0, 0.14, 0.0), _w(0.0, 1.08, 0.0), 0.015, stand_c,
            mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
            amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=s_lights, spec=0.4,
        )
        for a in (0.4, 2.5, 4.6):
            draw_capsule_3d(
                fb, cam, _w(0.0, 0.16, 0.0), _w(math.cos(a) * 0.24, 0.015, math.sin(a) * 0.24),
                0.012, brass_c * F32(0.65), mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=s_lights,
            )

        # Angled music desk
        R_desk = R @ rot_x(-0.56)
        desk_c = _w(0.0, 1.14, 0.03)
        vd, td, cd, md = self._desk_mesh
        rasterize_triangles(
            fb, cam, vd @ R_desk.T + desk_c[None, :], td, cd, mat_ids=md,
            light_dir=light_dir, light_col=light_col, amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
            point_lights=s_lights, spec_strength=0.28,
        )
        # Left & right ivory score pages resting on desk (fluttering slightly on heavy bass!)
        vp, tp, cp, mp = self._page_mesh
        staff_a = []
        staff_b = []
        for side in (-1.0, 1.0):
            R_pg = R_desk @ rot_y(side * (-0.08 - 0.14 * flutter))
            pg_c = desk_c + R_desk @ np.array([side * 0.118, 0.01, 0.016], F32)
            rasterize_triangles(
                fb, cam, vp @ R_pg.T + pg_c[None, :], tp, cp, mat_ids=mp,
                light_dir=light_dir, light_col=light_col, amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
                point_lights=s_lights, spec_strength=0.06, emissive=F32(0.06),
            )
            for row_y in (-0.08, -0.02, 0.04, 0.09):
                staff_a.append(pg_c + R_pg @ np.array([-0.075, row_y, 0.008], F32))
                staff_b.append(pg_c + R_pg @ np.array([0.075, row_y, 0.008], F32))
        draw_line_3d(
            fb, cam, np.asarray(staff_a, F32), np.asarray(staff_b, F32),
            hex_rgb("#2c2520"), width_px=0.9, mat_id=MAT_TERRAIN, alpha=0.65,
        )

    def draw_folding_chair(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        pos: np.ndarray,
        R: np.ndarray,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        point_lights: list,
    ) -> None:
        """Iconic Whiplash metal folding chair (either resting on studio floor OR hoisted by Gemma!)."""
        sx_c, _, _, ok_c = cam.project(pos + R @ np.array([0.0, 0.45, 0.0], F32))
        if not bool(ok_c) or float(sx_c) < -fb.W * 0.35 or float(sx_c) > fb.W * 1.35:
            return
        steel = hex_rgb("#5a6474")
        c_lights = point_lights[:2]

        def _w(lx, ly, lz):
            return pos + R @ np.array([lx, ly, lz], F32)

        # X-frame tubular steel legs & backrest uprights
        for sx in (-0.21, 0.21):
            # Front leg up to backrest top
            draw_capsule_3d(
                fb, cam, _w(sx, 0.0, 0.22), _w(sx, 0.84, -0.22), 0.015, steel,
                mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=c_lights, spec=0.5,
            )
            # Rear leg crossing to front seat rail
            draw_capsule_3d(
                fb, cam, _w(sx, 0.0, -0.22), _w(sx, 0.45, 0.16), 0.014, steel * F32(0.85),
                mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=c_lights, spec=0.45,
            )
        # Top crossbar
        draw_capsule_3d(
            fb, cam, _w(-0.21, 0.84, -0.22), _w(0.21, 0.84, -0.22), 0.015, steel,
            mat_id=MAT_METAL, light_dir=light_dir, light_col=light_col,
            amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=c_lights, spec=0.5,
        )

        # Seat pan & backrest panel
        vs, ts, cs, ms = self._chair_seat
        seat_c = _w(0.0, 0.44, 0.01)
        rasterize_triangles(
            fb, cam, vs @ R.T + seat_c[None, :], ts, cs, mat_ids=ms,
            light_dir=light_dir, light_col=light_col, amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
            point_lights=c_lights, spec_strength=0.42,
        )
        vb, tb, cb, mb = self._chair_back
        back_c = _w(0.0, 0.72, -0.17)
        R_b = R @ rot_x(-0.18)
        rasterize_triangles(
            fb, cam, vb @ R_b.T + back_c[None, :], tb, cb, mat_ids=mb,
            light_dir=light_dir, light_col=light_col, amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
            point_lights=c_lights, spec_strength=0.45,
        )

    def draw_side_stool(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        point_lights: list,
    ) -> None:
        """Small wooden studio stool on stage right (holds metronome when resting)."""
        p = STOOL_POS
        sx_c, _, _, ok_c = cam.project(p + np.array([0.0, 0.4, 0.0], F32))
        if not bool(ok_c) or float(sx_c) < -fb.W * 0.3 or float(sx_c) > fb.W * 1.3:
            return
        wood_d = hex_rgb("#341c0e")
        s_lights = point_lights[:1]
        for a in (0.4, 2.5, 4.6):
            draw_capsule_3d(
                fb, cam,
                p + np.array([math.cos(a) * 0.16, 0.0, math.sin(a) * 0.16], F32),
                p + np.array([math.cos(a) * 0.11, 0.62, math.sin(a) * 0.11], F32),
                0.016, wood_d, mat_id=MAT_WOOD, light_dir=light_dir, light_col=light_col,
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=s_lights,
            )
        vs, ts, cs, ms = self._stool_top
        rasterize_triangles(
            fb, cam, vs + (p + np.array([0.0, 0.63, 0.0], F32))[None, :], ts, cs, mat_ids=ms,
            light_dir=light_dir, light_col=light_col, amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
            point_lights=s_lights, spec_strength=0.22,
        )

    def draw_metronome(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        pos: np.ndarray,
        R: np.ndarray,
        scale: float,
        beat_index: int,
        beat_phase: float,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        point_lights: list,
    ) -> None:
        """Pyramid walnut/brass studio metronome with glowing tempo pendulum ticking on the beat!"""
        sc = F32(scale)
        vm, tm, cm, mm = self._metro_mesh
        vw = (vm * sc) @ R.T + pos[None, :]
        rasterize_triangles(
            fb, cam, vw, tm, cm, mat_ids=mm,
            light_dir=light_dir, light_col=light_col, amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
            point_lights=point_lights, spec_strength=0.45,
        )

        # Swinging glowing pendulum wand strictly synced to beat_index + beat_phase!
        # Even beats swing left -> right, odd beats right -> left!
        sign = 1.0 if (beat_index % 2 == 0) else -1.0
        pend_ang = sign * math.cos(beat_phase * math.pi) * 0.48
        pivot = pos + (R @ np.array([0.0, 0.07 * scale, 0.105 * scale], F32))
        tip = pivot + (R @ np.array([math.sin(pend_ang) * 0.34 * scale, math.cos(pend_ang) * 0.34 * scale, 0.01 * scale], F32))
        weight = pivot + (R @ np.array([math.sin(pend_ang) * 0.24 * scale, math.cos(pend_ang) * 0.24 * scale, 0.012 * scale], F32))

        is_downbeat = (beat_index % 4 == 0) and (beat_phase < 0.25)
        tick_flash = max(0.0, 1.0 - beat_phase * 5.0)
        wand_col = np.array([1.0, 0.96, 0.78], F32)
        if look["wall_style"] == "acoustic":
            led_col = np.array([0.28, 0.96, 1.00], F32) if not is_downbeat else np.array([1.00, 0.50, 0.26], F32)
        else:
            led_col = np.array([1.00, 0.80, 0.26], F32) if not is_downbeat else np.array([1.00, 0.32, 0.20], F32)

        draw_line_3d(fb, cam, pivot, tip, wand_col, width_px=max(1.2, 1.8 * scale), mat_id=MAT_GLOW, additive=False)
        draw_ellipsoid_3d(
            fb, cam, weight, 0.036 * scale, led_col,
            mat_id=MAT_GLOW, light_dir=light_dir, light_col=light_col,
            amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"], point_lights=point_lights,
            emissive=0.55 + 0.65 * tick_flash,
        )
        if tick_flash > 0.12:
            sx, sy, sd, ok = cam.project(weight)
            if bool(ok):
                fb.get_stamper().soft_splat(
                    fb, sx, sy, sd - F32(0.04),
                    cam.pixel_radius(0.11 * scale * (0.7 + 0.6 * tick_flash), sd),
                    led_col * F32(tick_flash * 0.90),
                    additive=True, mat_id=MAT_GLOW, depth_test=True,
                )

    def draw_volumetric_spotlight(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        spot_gain: float,
        energy: float,
        mode: str,
    ) -> None:
        """Lush chiaroscuro overhead volumetric spotlight cone (dramatic backlit shaft!)."""
        base_int = (0.21 if mode == "blocks" else 0.12) * spot_gain * (0.92 + 0.16 * energy)
        draw_volumetric_beam_3d(
            fb, cam,
            SPOT_ORIGIN + np.array([0.0, -0.14, -0.10], F32),
            SPOT_TARGET + np.array([0.0, -0.05, -0.28], F32),
            r_start=0.22,
            r_end=2.25,
            color=look["beam_col"],
            intensity=base_int,
            mat_id=MAT_GLOW,
            depth_fade=True,
        )
        # Tighter glowing upper tungsten shaft pouring from the lamp can without washing out front faces!
        draw_volumetric_beam_3d(
            fb, cam,
            SPOT_ORIGIN + np.array([0.0, -0.14, -0.10], F32),
            SPOT_TARGET + np.array([-0.14, 0.55, -0.52], F32),
            r_start=0.14,
            r_end=1.08,
            color=look["spot_col"],
            intensity=base_int * 0.62,
            mat_id=MAT_GLOW,
            depth_fade=True,
        )
