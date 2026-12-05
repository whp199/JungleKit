# SPDX-License-Identifier: AGPL-3.0-or-later
"""3D concert stage, venue worlds, lighting rigs, and 7 audio-synced instruments for BandScene.

Provides:
  - Three distinct live-concert venue looks:
      * "jazz_lounge"      — Velvet Jazz Club (warm amber wood, indigo velvet, tungsten & cyan spots)
      * "rooftop_twilight" — Starlight Rooftop Live (twilight gradient sky, bokeh city skyline, fairy lights)
      * "festival_dome"    — Prism Arena Live (futuristic curved dome, rainbow volumetric fans, LED EQ wall)
  - Shared stage slot coordinates ensuring all 7 LLM-tans (Dipsy, Mini-chan, Chonk,
    Gemma-chan, Neon-chan, Kimi-chan, Inky) have unobstructed sightlines across every tier.
  - Fast analytic venue backdrop & glossy reflective concert stage floor renderer.
  - Batched static concert stage + Grand Piano body/open lid + Dual-Tier Synth rig +
    Drum Kit hardware stands + Chrome Mic Stand + Inky's glossy ink pool (1 fast draw call!).
  - Batched dynamic 3D instruments:
      1. Chonk's flexing kick drum (with fiery paw emblem), chrome snare, toms & wobbling cymbals
      2. Dipsy's golden harp strings & rippling illuminated piano keys
      3. Neon-chan's live holographic waveform & pulsing cyan/magenta synth pads
      4. Mini-chan's sleek Black/White/Teal Electric Lead Guitar
      5. Gemma-chan's luminous Cyan/Pink Lead Keytar
      6. Kimi-chan's Monochrome White-Piped Electric Bass Guitar
      7. Inky's luminous Violet-Trimmed Electric Violin, diagonal gliding bow & violet ink ripples
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ._gfx3d import (
    F32,
    I32,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WATER,
    MAT_WOOD,
    U8,
    Camera3D,
    FrameBuffer3D,
    draw_line_3d,
    draw_volumetric_beam_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    v3,
)

# -----------------------------------------------------------------------------
# Shared Tiered Stage Elevations & Unobstructed 7-Lane Concert Formation
# -----------------------------------------------------------------------------
STAGE_Y = 0.34
WING_Y = 0.56
SYNTH_Y = 0.78
DRUM_Y = 0.96

# Musician anchor points: (pos3, base_yaw, scale, seated)
# Interleaved 7-column concert arc across 3 tiers -> zero occlusion in wide shot!
STAGE_SLOTS = {
    "dipsy": (np.array([-3.58, WING_Y + 0.10, -0.50], F32), 0.76, 1.02, True),
    "mini":  (np.array([-2.04, STAGE_Y, 0.78], F32), 0.26, 1.04, False),
    "chonk": (np.array([-0.82, DRUM_Y + 0.06, -1.66], F32), 0.10, 1.02, True),
    "gemma": (np.array([0.16, STAGE_Y, 1.08], F32), -0.04, 1.08, False),
    "neon":  (np.array([1.40, SYNTH_Y, -1.34], F32), -0.22, 1.02, False),
    "kimi":  (np.array([2.14, STAGE_Y, 0.74], F32), -0.28, 1.04, False),
    "inky":  (np.array([3.52, WING_Y, -0.44], F32), -0.48, 1.04, False),
}

# Instrument world anchors linked to stage slots
PIANO_ORIGIN = np.array([-3.04, WING_Y, -0.92], F32)
PIANO_YAW = 0.76
KIT_ORIGIN = np.array([-0.77, DRUM_Y, -1.14], F32)
KIT_YAW = 0.10
SYNTH_ORIGIN = np.array([1.28, SYNTH_Y, -0.84], F32)
SYNTH_YAW = -0.22
MIC_POS = np.array([0.62, STAGE_Y, 1.30], F32)
INK_POOL_POS = np.array([3.52, WING_Y + 0.004, -0.44], F32)

# Venue architectural bounds
ROOM_BACK_Z = -3.85
ROOM_SIDE_X = 6.40
ROOM_CEIL_Y = 5.40


# -----------------------------------------------------------------------------
# 3 Live Concert Venue Palettes & Looks
# -----------------------------------------------------------------------------
LOOKS = {
    "jazz_lounge": {
        "name": "Velvet Jazz Club",
        "style": "jazz",
        "sky_top": hex_rgb("#070610"),
        "sky_mid": hex_rgb("#130d20"),
        "sky_hor": hex_rgb("#241420"),
        "wall_base": hex_rgb("#1a0f09"),
        "wall_slat": hex_rgb("#462714"),
        "wall_groove": hex_rgb("#090503"),
        "curtain_a": hex_rgb("#101430"),
        "curtain_b": hex_rgb("#222858"),
        "trim_col": hex_rgb("#e0a642"),
        "stage_top": hex_rgb("#2b1810"),
        "stage_side": hex_rgb("#180d08"),
        "stage_lip": hex_rgb("#ffb444"),
        "stage_lip2": hex_rgb("#38d6f0"),
        "floor_a": hex_rgb("#160e0a"),
        "floor_b": hex_rgb("#0f0907"),
        "spot_a": np.array([1.24, 0.86, 0.42], F32),   # warm golden tungsten
        "spot_b": np.array([0.32, 0.88, 1.18], F32),   # cool jazz club cyan
        "spot_c": np.array([1.06, 0.48, 0.92], F32),   # velvet rose-violet
        "spot_d": np.array([1.14, 0.98, 0.72], F32),   # warm crisp front hero key
        "eq_lo": hex_rgb("#e49430"),
        "eq_mid": hex_rgb("#e86074"),
        "eq_hi": hex_rgb("#36d4f2"),
        "drum_shell": hex_rgb("#96261c"),
        "drum_head": hex_rgb("#f6ebd4"),
        "cymbal": hex_rgb("#e6bc4e"),
        "cymbal_hi": hex_rgb("#fff2a8"),
        "chrome": hex_rgb("#ccd4e0"),
        "amb_sky": np.array([0.22, 0.19, 0.25], F32),
        "amb_gnd": np.array([0.11, 0.08, 0.08], F32),
        "exposure": 1.12,
        "vignette": 0.24,
        "has_confetti": False,
    },
    "rooftop_twilight": {
        "name": "Starlight Rooftop Live",
        "style": "rooftop",
        "sky_top": hex_rgb("#07081e"),
        "sky_mid": hex_rgb("#1f1a4a"),
        "sky_hor": hex_rgb("#9e4650"),
        "sunset_glow": hex_rgb("#ea864c"),
        "wall_base": hex_rgb("#0b0c1c"),
        "wall_slat": hex_rgb("#161a32"),
        "wall_groove": hex_rgb("#060712"),
        "curtain_a": hex_rgb("#141930"),
        "curtain_b": hex_rgb("#242e52"),
        "trim_col": hex_rgb("#ffd078"),
        "stage_top": hex_rgb("#261c18"),
        "stage_side": hex_rgb("#16121a"),
        "stage_lip": hex_rgb("#ffbe62"),
        "stage_lip2": hex_rgb("#58d4ff"),
        "floor_a": hex_rgb("#141522"),
        "floor_b": hex_rgb("#0e0f1a"),
        "spot_a": np.array([1.20, 0.86, 0.50], F32),   # warm twilight amber
        "spot_b": np.array([0.46, 0.84, 1.24], F32),   # starlight sky-blue
        "spot_c": np.array([1.14, 0.54, 0.80], F32),   # sunset coral-pink
        "spot_d": np.array([1.12, 0.96, 0.78], F32),   # warm fairy-light key
        "eq_lo": hex_rgb("#ff9848"),
        "eq_mid": hex_rgb("#f05898"),
        "eq_hi": hex_rgb("#52d4ff"),
        "drum_shell": hex_rgb("#b03a24"),
        "drum_head": hex_rgb("#f8f0de"),
        "cymbal": hex_rgb("#e8c056"),
        "cymbal_hi": hex_rgb("#fff4ae"),
        "chrome": hex_rgb("#ced8e8"),
        "amb_sky": np.array([0.23, 0.21, 0.32], F32),
        "amb_gnd": np.array([0.11, 0.09, 0.12], F32),
        "exposure": 1.13,
        "vignette": 0.20,
        "has_confetti": False,
    },
    "festival_dome": {
        "name": "Prism Arena Live",
        "style": "arena",
        "sky_top": hex_rgb("#040514"),
        "sky_mid": hex_rgb("#100b2b"),
        "sky_hor": hex_rgb("#221046"),
        "wall_base": hex_rgb("#080a1c"),
        "wall_slat": hex_rgb("#151a3a"),
        "wall_groove": hex_rgb("#040510"),
        "curtain_a": hex_rgb("#120d2c"),
        "curtain_b": hex_rgb("#281a58"),
        "trim_col": hex_rgb("#34ecff"),
        "stage_top": hex_rgb("#13162a"),
        "stage_side": hex_rgb("#0a0c1b"),
        "stage_lip": hex_rgb("#2ae8ff"),
        "stage_lip2": hex_rgb("#ff48c4"),
        "floor_a": hex_rgb("#0a0c1c"),
        "floor_b": hex_rgb("#060814"),
        "spot_a": np.array([0.26, 0.96, 1.32], F32),   # prism electric cyan
        "spot_b": np.array([1.28, 0.34, 0.96], F32),   # prism hot magenta
        "spot_c": np.array([1.22, 0.88, 0.28], F32),   # prism solar gold
        "spot_d": np.array([0.96, 1.00, 1.20], F32),   # crisp concert white-blue
        "eq_lo": hex_rgb("#22dcff"),
        "eq_mid": hex_rgb("#a046ff"),
        "eq_hi": hex_rgb("#ff40b4"),
        "drum_shell": hex_rgb("#d64420"),
        "drum_head": hex_rgb("#f4f6ff"),
        "cymbal": hex_rgb("#f0c654"),
        "cymbal_hi": hex_rgb("#fff6b6"),
        "chrome": hex_rgb("#d6e2f2"),
        "amb_sky": np.array([0.21, 0.22, 0.35], F32),
        "amb_gnd": np.array([0.09, 0.09, 0.16], F32),
        "exposure": 1.14,
        "vignette": 0.22,
        "has_confetti": True,
    },
}


# -----------------------------------------------------------------------------
# Rotation & Compact Mesh Building Helpers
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


_BOX_VERTS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=F32,
)
_BOX_TRIS = np.array(
    [
        [4, 5, 6], [4, 6, 7],  # +Z front
        [1, 0, 3], [1, 3, 2],  # -Z back
        [7, 6, 2], [7, 2, 3],  # +Y top
        [0, 1, 5], [0, 5, 4],  # -Y bottom
        [5, 1, 2], [5, 2, 6],  # +X right
        [0, 4, 7], [0, 7, 3],  # -X left
    ],
    dtype=I32,
)


class MeshPack:
    """Packs multiple boxes, cylinders, and prisms into a single fast rasterize_triangles batch."""

    def __init__(self) -> None:
        self._v: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._c: list[np.ndarray] = []
        self._m: list[np.ndarray] = []
        self._e: list[np.ndarray] = []
        self._vc = 0

    def add_mesh(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        cols: np.ndarray,
        mats: np.ndarray,
        emissive=None,
    ) -> None:
        n_t = len(tris)
        self._v.append(np.asarray(verts, F32))
        self._t.append(np.asarray(tris, I32) + I32(self._vc))
        self._c.append(np.asarray(cols, F32))
        self._m.append(np.asarray(mats, U8))
        if emissive is None:
            self._e.append(np.zeros((n_t, 3), F32))
        else:
            ea = np.asarray(emissive, F32)
            if ea.ndim == 0:
                self._e.append(np.asarray(cols, F32) * ea)
            elif ea.ndim == 1:
                self._e.append(np.broadcast_to(ea.reshape(1, 3), (n_t, 3)).copy())
            else:
                self._e.append(ea)
        self._vc += len(verts)

    def add_pack_transformed(self, pack, origin: np.ndarray, R: np.ndarray | None = None, scale: float = 1.0) -> None:
        v, t, c, m, e = pack
        vw = v * F32(scale) if scale != 1.0 else v
        if R is not None:
            vw = vw @ R.T
        vw = (vw + origin[None, :]).astype(F32)
        self.add_mesh(vw, t, c, m, emissive=e)

    def add_box(
        self,
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        color,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        mat: int = MAT_METAL,
        face_tint: Sequence[float] | None = None,
        emissive=None,
    ) -> None:
        v = _BOX_VERTS.copy()
        v[:, 0] *= F32(hx)
        v[:, 1] *= F32(hy)
        v[:, 2] *= F32(hz)
        if abs(yaw) > 1e-6 or abs(pitch) > 1e-6 or abs(roll) > 1e-6:
            R = rot_euler(yaw, pitch, roll)
            v = v @ R.T
        v[:, 0] += F32(cx)
        v[:, 1] += F32(cy)
        v[:, 2] += F32(cz)
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (12, 3)).copy()
        if face_tint is not None:
            for fi in range(6):
                cols[2 * fi : 2 * fi + 2] *= F32(face_tint[fi])
        mats = np.full(12, int(mat), U8)
        self.add_mesh(v, _BOX_TRIS, cols, mats, emissive=emissive)

    def add_cylinder(
        self,
        cx: float,
        cy: float,
        cz: float,
        radius: float,
        height: float,
        n_seg: int = 8,
        axis: str = "y",
        shell_col=(0.5, 0.5, 0.5),
        top_col=None,
        bot_col=None,
        mat: int = MAT_METAL,
        head_mat: int | None = None,
        emissive=None,
        rot: np.ndarray | None = None,
    ) -> None:
        v, t, c, m = build_cylinder_mesh(
            radius=radius,
            height=height,
            n_seg=n_seg,
            axis=axis,
            shell_col=shell_col,
            top_col=shell_col if top_col is None else top_col,
            bot_col=shell_col if bot_col is None else bot_col,
            shell_mat=mat,
            head_mat=mat if head_mat is None else head_mat,
            add_rims=False,
        )
        if rot is not None:
            v = v @ rot.T
        v = v + np.array([cx, cy, cz], F32)[None, :]
        self.add_mesh(v, t, c, m, emissive=emissive)

    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate(self._v, axis=0).astype(F32),
            np.concatenate(self._t, axis=0).astype(I32),
            np.concatenate(self._c, axis=0).astype(F32),
            np.concatenate(self._m, axis=0).astype(U8),
            np.concatenate(self._e, axis=0).astype(F32),
        )


def build_cylinder_mesh(
    radius: float,
    height: float,
    n_seg: int = 10,
    axis: str = "y",
    cap_top: bool = True,
    cap_bot: bool = True,
    shell_col=(0.6, 0.2, 0.2),
    top_col=(0.94, 0.90, 0.80),
    bot_col=(0.82, 0.78, 0.68),
    rim_col=(0.80, 0.84, 0.90),
    shell_mat: int = MAT_WOOD,
    head_mat: int = MAT_TERRAIN,
    rim_mat: int = MAT_METAL,
    add_rims: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp CCW-outward cylinder mesh centered at origin."""
    ang = np.linspace(0.0, math.tau, n_seg, endpoint=False, dtype=F32)
    ca, sa = np.cos(ang), np.sin(ang)
    hy = F32(height * 0.5)
    r = F32(radius)

    verts: list[list[float]] = []
    tris: list[list[int]] = []
    cols: list[np.ndarray] = []
    mats: list[int] = []

    sc, tc, bc, rc = v3(shell_col), v3(top_col), v3(bot_col), v3(rim_col)

    def _pt(u: float, v_ax: float, w: float) -> list[float]:
        return [u, w, v_ax] if axis == "z" else [u, v_ax, w]

    b0 = len(verts)
    for i in range(n_seg):
        verts.append(_pt(float(ca[i] * r), float(-hy), float(sa[i] * r)))
    t0 = len(verts)
    for i in range(n_seg):
        verts.append(_pt(float(ca[i] * r), float(hy), float(sa[i] * r)))

    for i in range(n_seg):
        j = (i + 1) % n_seg
        if axis == "z":
            tris.extend(([b0 + i, b0 + j, t0 + j], [b0 + i, t0 + j, t0 + i]))
        else:
            tris.extend(([b0 + i, t0 + i, t0 + j], [b0 + i, t0 + j, b0 + j]))
        sh = F32(0.92 + 0.14 * (1 if i % 2 == 0 else 0))
        cols.extend((sc * sh, sc * sh))
        mats.extend((shell_mat, shell_mat))

    if add_rims:
        rr = F32(radius * 1.048)
        rh = F32(min(height * 0.15, 0.032))
        for sign in (-1.0, 1.0):
            y_hi = float(hy + rh * 0.35) if sign > 0 else float(-hy + rh * 0.85)
            y_lo = float(hy - rh * 0.85) if sign > 0 else float(-hy - rh * 0.35)
            rb0 = len(verts)
            for i in range(n_seg):
                verts.append(_pt(float(ca[i] * rr), y_lo, float(sa[i] * rr)))
            rt0 = len(verts)
            for i in range(n_seg):
                verts.append(_pt(float(ca[i] * rr), y_hi, float(sa[i] * rr)))
            for i in range(n_seg):
                j = (i + 1) % n_seg
                if axis == "z":
                    tris.extend(([rb0 + i, rb0 + j, rt0 + j], [rb0 + i, rt0 + j, rt0 + i]))
                else:
                    tris.extend(([rb0 + i, rt0 + i, rt0 + j], [rb0 + i, rt0 + j, rb0 + j]))
                cols.extend((rc, rc))
                mats.extend((rim_mat, rim_mat))

    if cap_top:
        ct = len(verts)
        verts.append(_pt(0.0, float(hy + 0.004), 0.0))
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([ct, t0 + i, t0 + j] if axis == "z" else [ct, t0 + j, t0 + i])
            cols.append(tc)
            mats.append(head_mat)

    if cap_bot:
        cb = len(verts)
        verts.append(_pt(0.0, float(-hy - 0.004), 0.0))
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([cb, b0 + j, b0 + i] if axis == "z" else [cb, b0 + i, b0 + j])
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
    n_seg: int = 10,
    bow_col=(0.90, 0.72, 0.30),
    bell_col=(1.00, 0.92, 0.56),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shallow conical brass cymbal mesh with raised bell dome (local Y-up)."""
    ang = np.linspace(0.0, math.tau, n_seg, endpoint=False, dtype=F32)
    ca, sa = np.cos(ang), np.sin(ang)
    r_bell, r_out = float(radius * 0.28), float(radius)

    verts: list[list[float]] = [[0.0, 0.042, 0.0]]
    r1 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_bell), 0.014, float(sa[i] * r_bell)])
    r2 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_out), -0.012, float(sa[i] * r_out)])

    tris, cols, mats = [], [], []
    bc, bl = v3(bow_col), v3(bell_col)
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append([0, r1 + j, r1 + i])
        cols.append(bl)
        mats.append(MAT_METAL)
        tris.extend(([r1 + i, r1 + j, r2 + j], [r1 + i, r2 + j, r2 + i]))
        sh = F32(0.88 + 0.16 * math.sin(i * 1.4))
        cols.extend((bc * sh, bc * sh))
        mats.extend((MAT_METAL, MAT_METAL))
    return (
        np.asarray(verts, F32),
        np.asarray(tris, I32),
        np.asarray(cols, F32),
        np.asarray(mats, U8),
    )


# -----------------------------------------------------------------------------
# Precomputed Static Instrument Sub-Packs (baked into 1 fast static stage mesh!)
# -----------------------------------------------------------------------------
def _build_grand_piano_local():
    """Glossy ebony concert grand piano with audience-facing open lid & golden harp!"""
    mp = MeshPack()
    ebony = hex_rgb("#11131d")
    ebony_hi = hex_rgb("#242a40")
    gold_harp = hex_rgb("#e0ac3c")
    gold_hi = hex_rgb("#ffe278")
    royal_velvet = hex_rgb("#1d4cc0")
    ivory = hex_rgb("#f7f4ec")

    # 3 tapered legs + golden brass pedal lyre
    for lx, lz in ((-0.52, -0.22), (0.52, -0.22), (0.04, 0.88)):
        mp.add_cylinder(lx, 0.34, lz, 0.040, 0.68, n_seg=6, shell_col=ebony_hi, mat=MAT_WOOD)
        mp.add_cylinder(lx, 0.03, lz, 0.026, 0.06, n_seg=6, shell_col=gold_harp, mat=MAT_METAL)
    mp.add_box(0.0, 0.28, -0.14, 0.08, 0.22, 0.020, ebony_hi, mat=MAT_WOOD)
    mp.add_box(0.0, 0.08, -0.16, 0.10, 0.024, 0.050, gold_hi, mat=MAT_METAL)

    # Sculpted 3-tier curved glossy ebony soundbox
    mp.add_box(0.00, 0.78, 0.04, 0.62, 0.135, 0.32, ebony, mat=MAT_METAL, face_tint=(1.0, 0.85, 1.38, 0.5, 1.05, 1.05))
    mp.add_box(-0.08, 0.78, 0.50, 0.48, 0.130, 0.28, ebony, yaw=0.08, mat=MAT_METAL, face_tint=(1.0, 0.85, 1.35, 0.5, 1.05, 1.05))
    mp.add_box(-0.18, 0.78, 0.88, 0.32, 0.125, 0.20, ebony, yaw=0.16, mat=MAT_METAL, face_tint=(1.0, 0.85, 1.35, 0.5, 1.05, 1.05))

    # Gleaming Golden Cast-Iron Harp & Royal-Blue Soundboard Felt wide open toward audience!
    mp.add_box(-0.02, 0.925, 0.14, 0.52, 0.018, 0.26, gold_harp, mat=MAT_GLOW, emissive=0.22)
    mp.add_box(-0.10, 0.925, 0.56, 0.38, 0.018, 0.24, gold_hi * F32(0.90), mat=MAT_GLOW, emissive=0.20)
    mp.add_box(0.00, 0.938, -0.06, 0.54, 0.015, 0.04, royal_velvet, mat=MAT_TERRAIN)

    # Keyboard cheek blocks, keybed & crisp ivory + ebony keys strip
    mp.add_box(0.0, 0.68, -0.34, 0.63, 0.040, 0.14, ebony_hi, mat=MAT_METAL)
    mp.add_box(0.0, 0.732, -0.36, 0.56, 0.020, 0.105, ivory, mat=MAT_TERRAIN, emissive=0.16)
    mp.add_box(0.0, 0.752, -0.32, 0.50, 0.012, 0.036, ebony, mat=MAT_METAL)
    # Music desk with illuminated ivory sheet music
    mp.add_box(0.0, 1.03, -0.22, 0.34, 0.12, 0.016, ebony_hi, pitch=0.28, mat=MAT_WOOD)
    mp.add_box(0.0, 1.04, -0.24, 0.25, 0.09, 0.012, ivory, pitch=0.28, mat=MAT_TERRAIN, emissive=0.18)

    # Open Glossy Ebony Lid HINGED on back (+X) edge, PROPPED OPEN toward audience (-X)!
    # Reveals the gleaming golden harp & strings directly to the front & stage-left cameras!
    mp.add_box(
        0.04, 1.24, 0.26, 0.58, 0.022, 0.52, ebony_hi,
        roll=-0.52, mat=MAT_METAL, face_tint=(1.0, 0.9, 1.38, 1.25, 1.0, 1.0),
    )
    mp.add_box(
        -0.04, 1.28, 0.76, 0.38, 0.020, 0.26, ebony_hi,
        yaw=0.12, roll=-0.52, mat=MAT_METAL, face_tint=(1.0, 0.9, 1.35, 1.25, 1.0, 1.0),
    )
    # Golden brass lid prop rod on the audience-facing (-X) rim!
    mp.add_cylinder(-0.44, 1.22, 0.16, 0.015, 0.58, n_seg=6, shell_col=gold_hi, mat=MAT_GLOW, emissive=0.25)

    # Royal-blue cushioned piano bench for Dipsy
    mp.add_box(0.0, 0.45, -0.76, 0.35, 0.046, 0.15, royal_velvet, mat=MAT_TERRAIN)
    for bx in (-0.29, 0.29):
        mp.add_cylinder(bx, 0.22, -0.76, 0.022, 0.44, n_seg=6, shell_col=ebony_hi, mat=MAT_WOOD)
    return mp.build()


def _build_synth_station_local():
    """Neon-chan's dual-tier glowing cyan/magenta synthesizer rig + side holographic wave frame."""
    mp = MeshPack()
    frame = hex_rgb("#161a2c")
    chassis = hex_rgb("#1e2340")
    cyan = hex_rgb("#28f0ff")
    pink = hex_rgb("#ff4ad4")
    key_w = hex_rgb("#eaf8ff")

    # Sleek X-stand legs + crossbar
    for sx in (-0.42, 0.42):
        mp.add_box(sx, 0.38, 0.00, 0.026, 0.44, 0.030, frame, pitch=0.38, mat=MAT_METAL)
        mp.add_box(sx, 0.38, 0.00, 0.026, 0.44, 0.030, frame, pitch=-0.38, mat=MAT_METAL)
    mp.add_box(0.0, 0.40, 0.0, 0.46, 0.022, 0.022, frame, mat=MAT_METAL)

    # Lower 61-key cyan synth tier
    mp.add_box(0.0, 0.76, 0.04, 0.58, 0.044, 0.20, chassis, mat=MAT_METAL)
    mp.add_box(0.0, 0.81, 0.09, 0.52, 0.015, 0.115, key_w, mat=MAT_TERRAIN, emissive=0.18)
    mp.add_box(0.0, 0.76, 0.245, 0.58, 0.018, 0.014, cyan, mat=MAT_GLOW, emissive=0.92)

    # Upper tilted magenta synth tier
    mp.add_box(0.0, 1.00, -0.06, 0.50, 0.038, 0.15, chassis, pitch=-0.26, mat=MAT_METAL)
    mp.add_box(0.0, 1.05, -0.03, 0.44, 0.014, 0.090, key_w, pitch=-0.26, mat=MAT_TERRAIN, emissive=0.18)
    mp.add_box(0.0, 1.00, 0.098, 0.50, 0.016, 0.014, pink, pitch=-0.26, mat=MAT_GLOW, emissive=0.92)

    # Side holographic synth wave frame on stage-right edge
    mp.add_box(0.66, 1.18, -0.06, 0.23, 0.15, 0.012, hex_rgb("#0b1830"), yaw=-0.36, mat=MAT_GLOW, emissive=0.22)
    mp.add_box(0.66, 1.33, -0.06, 0.24, 0.012, 0.016, cyan, yaw=-0.36, mat=MAT_GLOW, emissive=0.92)
    mp.add_box(0.66, 1.03, -0.06, 0.24, 0.012, 0.016, pink, yaw=-0.36, mat=MAT_GLOW, emissive=0.92)
    return mp.build()


def _build_drum_stands_local():
    """Chonk's static chrome drum stands & throne."""
    mp = MeshPack()
    ch = hex_rgb("#c8d0dc")
    ch_d = hex_rgb("#7e8898")
    for lx, ly0, ly1, lz, rad in (
        (-0.38, 0.02, 0.59, -0.22, 0.016),
        (-0.72, 0.02, 0.96, -0.18, 0.014),
        (-0.82, 0.02, 1.24, 0.12, 0.015),
        (0.82, 0.02, 1.12, 0.04, 0.015),
        (0.00, 0.64, 0.80, 0.02, 0.017),
        (0.36, 0.02, 0.48, -0.30, 0.012),
        (0.68, 0.02, 0.48, -0.16, 0.012),
    ):
        mp.add_cylinder(lx, 0.5 * (ly0 + ly1), lz, rad, ly1 - ly0, n_seg=6, shell_col=ch, mat=MAT_METAL)
    mp.add_cylinder(0.0, 0.22, -0.62, 0.022, 0.42, n_seg=6, shell_col=ch_d, mat=MAT_METAL)
    mp.add_cylinder(0.0, 0.45, -0.62, 0.17, 0.075, n_seg=8, shell_col=hex_rgb("#261c1c"), top_col=hex_rgb("#382828"), mat=MAT_TERRAIN)
    for bx, bz in ((-0.38, -0.22), (-0.72, -0.18), (-0.82, 0.12), (0.82, 0.04)):
        mp.add_box(bx, 0.03, bz, 0.18, 0.014, 0.015, ch_d, yaw=0.4, mat=MAT_METAL)
        mp.add_box(bx, 0.03, bz, 0.18, 0.014, 0.015, ch_d, yaw=-0.8, mat=MAT_METAL)
    return mp.build()


def _build_mic_stand_local():
    """Gemma-chan's sleek chrome concert mic stand angled gracefully from her stage-left side."""
    mp = MeshPack()
    ch = hex_rgb("#c8d2e2")
    dk = hex_rgb("#1c202c")
    cyan = hex_rgb("#48d8ff")
    mp.add_cylinder(0.0, 0.020, 0.0, 0.14, 0.036, n_seg=8, shell_col=dk, top_col=hex_rgb("#2a3040"), mat=MAT_METAL)
    mp.add_cylinder(0.0, 0.66, 0.0, 0.014, 1.28, n_seg=6, shell_col=ch, mat=MAT_METAL)
    mp.add_box(-0.18, 1.32, -0.09, 0.22, 0.012, 0.012, ch, yaw=-0.42, pitch=0.14, mat=MAT_METAL)
    mp.add_cylinder(-0.37, 1.35, -0.16, 0.032, 0.078, n_seg=8, axis="z", shell_col=ch, top_col=cyan, mat=MAT_METAL)
    return mp.build()


# -----------------------------------------------------------------------------
# Precomputed Rooftop Skyline, Stars & Fairy Lights Data
# -----------------------------------------------------------------------------
def _build_rooftop_skyline():
    rng = np.random.default_rng(2026)
    n_b = 26
    b_u0 = np.linspace(-1.25, 1.18, n_b, dtype=F32)
    b_w = rng.uniform(0.065, 0.125, n_b).astype(F32)
    b_h = rng.uniform(0.06, 0.24, n_b).astype(F32)
    center_dip = np.clip(np.abs(b_u0 + b_w * F32(0.5)) * F32(0.85), F32(0.28), F32(1.0))
    b_h = (b_h * (F32(0.55) + F32(0.75) * center_dip)).astype(F32)

    star_az = rng.uniform(-1.3, 1.3, 85).astype(F32)
    star_el = rng.uniform(0.16, 0.68, 85).astype(F32)
    star_dirs = np.stack(
        (np.sin(star_az) * np.cos(star_el), np.sin(star_el), -np.cos(star_az) * np.cos(star_el)),
        axis=-1,
    ).astype(F32)
    star_br = rng.uniform(0.45, 1.0, 85).astype(F32)
    star_ph = rng.uniform(0.0, math.tau, 85).astype(F32)
    star_tint = rng.choice(3, 85)

    bokeh_az = rng.uniform(-1.05, 1.05, 34).astype(F32)
    bokeh_el = rng.uniform(-0.01, 0.14, 34).astype(F32)
    bokeh_pos = np.stack(
        (np.sin(bokeh_az) * F32(28.0), F32(1.2) + bokeh_el * F32(18.0), -np.cos(bokeh_az) * F32(28.0)),
        axis=-1,
    ).astype(F32)
    bokeh_r = rng.uniform(0.32, 0.72, 34).astype(F32)
    bokeh_col_i = rng.integers(0, 4, 34)
    bokeh_ph = rng.uniform(0.0, math.tau, 34).astype(F32)

    fairy_pts, fairy_ph = [], []
    spans = (
        (np.array([-5.1, 4.08, -2.55], F32), np.array([5.1, 4.08, -2.55], F32), 0.70, 16),
        (np.array([-5.1, 3.94, -0.35], F32), np.array([5.1, 3.94, -0.35], F32), 0.62, 14),
        (np.array([-4.8, 3.86, 1.95], F32), np.array([4.8, 3.86, 1.95], F32), 0.54, 12),
    )
    for p0, p1, sag, cnt in spans:
        for k in range(1, cnt):
            u = k / cnt
            pt = p0 * F32(1.0 - u) + p1 * F32(u)
            pt[1] -= F32(4.0 * sag * u * (1.0 - u))
            fairy_pts.append(pt)
            fairy_ph.append(float(rng.uniform(0.0, math.tau)))
    return (
        (b_u0, b_w, b_h),
        (star_dirs, star_br, star_ph, star_tint),
        (bokeh_pos, bokeh_r, bokeh_col_i, bokeh_ph),
        (np.asarray(fairy_pts, F32), np.asarray(fairy_ph, F32)),
    )


_ROOFTOP_BLDG, _ROOFTOP_STARS, _ROOFTOP_BOKEH, _ROOFTOP_FAIRY = _build_rooftop_skyline()


# -----------------------------------------------------------------------------
# Precomputed Combined Static Concert Stage + Fixed Instrument Furniture!
# -----------------------------------------------------------------------------
def _build_stage_meshes() -> tuple[dict[str, tuple], tuple, tuple]:
    """Bake tiered stage + piano body + synth rig + drum stands + mic stand + ink pool into 1 mesh per venue!"""
    piano_local = _build_grand_piano_local()
    synth_local = _build_synth_station_local()
    drum_stands_local = _build_drum_stands_local()
    mic_local = _build_mic_stand_local()
    R_piano = rot_y(PIANO_YAW)
    R_synth = rot_y(SYNTH_YAW)
    R_kit = rot_y(KIT_YAW)

    stages: dict[str, tuple] = {}
    for key, look in LOOKS.items():
        mp = MeshPack()
        st_top, st_side = look["stage_top"], look["stage_side"]
        lip1, lip2, trim = look["stage_lip"], look["stage_lip2"], look["trim_col"]
        dark_cab, grille = hex_rgb("#13151e"), hex_rgb("#262b38")
        riser_top, riser_side = st_top * F32(1.12), st_side * F32(1.10)

        # 1. Main Wide Stage Deck + Front Step + Glowing Stage Lip
        mp.add_box(0.0, STAGE_Y * 0.5, -0.25, 4.60, STAGE_Y * 0.5, 2.10, st_side,
                   mat=MAT_WOOD if look["style"] != "arena" else MAT_METAL,
                   face_tint=(0.95, 0.72, 1.38, 0.5, 0.88, 0.88))
        mp.add_box(0.0, STAGE_Y - 0.02, -0.25, 4.62, 0.022, 2.12, st_top,
                   mat=MAT_WOOD if look["style"] != "arena" else MAT_ROAD,
                   face_tint=(1.0, 0.8, 1.18, 0.5, 0.92, 0.92))
        mp.add_box(0.0, 0.09, 1.98, 4.38, 0.09, 0.16, st_side * F32(0.92), mat=MAT_WOOD)
        mp.add_box(0.0, STAGE_Y - 0.018, 1.88, 4.50, 0.020, 0.025, lip1, mat=MAT_GLOW, emissive=0.72)

        # 2. Drum Riser (Chonk) & Synth Riser (Neon-chan)
        dh = DRUM_Y - STAGE_Y
        mp.add_box(-0.76, STAGE_Y + dh * 0.5, -1.42, 1.06, dh * 0.5, 0.80, riser_side,
                   mat=MAT_WOOD if look["style"] != "arena" else MAT_METAL,
                   face_tint=(1.0, 0.72, 1.32, 0.5, 0.90, 0.90))
        mp.add_box(-0.76, DRUM_Y - 0.015, -0.61, 1.04, 0.018, 0.022, lip1, mat=MAT_GLOW, emissive=0.78)

        sh = SYNTH_Y - STAGE_Y
        mp.add_box(1.28, STAGE_Y + sh * 0.5, -1.16, 0.82, sh * 0.5, 0.68, riser_side,
                   mat=MAT_METAL, face_tint=(1.0, 0.72, 1.32, 0.5, 0.90, 0.90))
        mp.add_box(1.28, SYNTH_Y - 0.015, -0.47, 0.80, 0.018, 0.022, lip2, mat=MAT_GLOW, emissive=0.82)

        # 3. Left Piano Wing (Dipsy) & Right Violin Wing (Inky)
        wh = WING_Y - STAGE_Y
        mp.add_box(-3.16, STAGE_Y + wh * 0.5, -0.70, 1.32, wh * 0.5, 0.96, riser_top,
                   mat=MAT_WOOD, face_tint=(1.0, 0.75, 1.28, 0.5, 0.92, 0.92))
        mp.add_box(-3.16, WING_Y - 0.014, 0.27, 1.28, 0.016, 0.020, lip1 * F32(0.90), mat=MAT_GLOW, emissive=0.62)

        mp.add_box(3.35, STAGE_Y + wh * 0.5, -0.52, 0.96, wh * 0.5, 0.84, riser_top,
                   mat=MAT_WOOD if look["style"] != "arena" else MAT_METAL,
                   face_tint=(1.0, 0.75, 1.28, 0.5, 0.92, 0.92))
        mp.add_box(3.35, WING_Y - 0.014, 0.33, 0.92, 0.016, 0.020, hex_rgb("#9b59ff"), mat=MAT_GLOW, emissive=0.72)

        # 4. Inky's Glossy Outer Liquid-Ink Puddle Disc baked seamlessly onto the right wing!
        mp.add_cylinder(
            float(INK_POOL_POS[0]), float(INK_POOL_POS[1]), float(INK_POOL_POS[2]),
            radius=0.58, height=0.016, n_seg=12, shell_col=hex_rgb("#07060d"),
            top_col=hex_rgb("#0a0816"), mat=MAT_WATER, head_mat=MAT_WATER,
        )

        # 5. Front Stage Wedge Monitors & Side Tube Amp Stacks
        for wx, wyaw in ((-2.45, 0.14), (-0.75, 0.05), (0.88, -0.05), (2.48, -0.14)):
            mp.add_box(wx, STAGE_Y + 0.11, 1.56, 0.25, 0.10, 0.16, dark_cab, yaw=wyaw, pitch=-0.34, mat=MAT_METAL)
            mp.add_box(wx, STAGE_Y + 0.13, 1.50, 0.20, 0.075, 0.02, grille, yaw=wyaw, pitch=-0.34, mat=MAT_METAL)
        for sx, ayaw, accent_c in ((-4.32, 0.42, hex_rgb("#26e6da")), (4.30, -0.42, hex_rgb("#eef2ff"))):
            mp.add_box(sx, STAGE_Y + 0.38, 0.48, 0.29, 0.38, 0.23, dark_cab, yaw=ayaw, mat=MAT_METAL)
            mp.add_box(sx, STAGE_Y + 0.38, 0.52, 0.23, 0.30, 0.21, grille, yaw=ayaw, mat=MAT_TERRAIN)
            mp.add_box(sx, STAGE_Y + 0.84, 0.48, 0.27, 0.11, 0.20, dark_cab * F32(1.2), yaw=ayaw, mat=MAT_METAL)
            mp.add_box(sx, STAGE_Y + 0.84, 0.68, 0.15, 0.026, 0.02, accent_c, yaw=ayaw, mat=MAT_GLOW, emissive=0.90)

        # 6. Venue Pillars / Rooftop Guardrail / Art-Deco Cornice / Arena LED Totems
        pillar_c = hex_rgb("#222634") if look["style"] != "jazz" else hex_rgb("#2d1b12")
        for sx in (-4.95, 4.95):
            mp.add_box(sx, 2.15, -2.55, 0.14, 2.15, 0.14, pillar_c, mat=MAT_METAL)
            if look["style"] == "rooftop":
                mp.add_box(sx, 2.05, 1.95, 0.07, 2.05, 0.07, pillar_c, mat=MAT_METAL)
        if look["style"] == "rooftop":
            mp.add_box(0.0, 0.96, -2.62, 5.10, 0.032, 0.032, hex_rgb("#3c445c"), mat=MAT_METAL)
            mp.add_box(0.0, 0.56, -2.62, 5.10, 0.022, 0.022, hex_rgb("#2e3548"), mat=MAT_METAL)
            for rx in (-3.6, -1.8, 0.0, 1.8, 3.6):
                mp.add_box(rx, 0.48, -2.62, 0.028, 0.48, 0.028, hex_rgb("#343c52"), mat=MAT_METAL)
            # Subtle glowing warm footlight bar along rooftop guardrail (keeps twilight skyline wide open!)
            mp.add_box(0.0, 0.99, -2.60, 4.85, 0.015, 0.016, lip1, mat=MAT_GLOW, emissive=0.72)
        elif look["style"] == "jazz":
            mp.add_box(0.0, 4.18, -2.55, 5.10, 0.10, 0.16, trim * F32(0.85), mat=MAT_METAL)
        else:
            for sx in (-4.75, 4.75):
                mp.add_box(sx, 2.25, -2.35, 0.08, 1.95, 0.08, lip1 if sx < 0 else lip2, mat=MAT_GLOW, emissive=0.75)

        # 7. Bake Fixed Concert Instruments right into the single static mesh (HUGE FPS win!)
        mp.add_pack_transformed(piano_local, PIANO_ORIGIN, R_piano)
        mp.add_pack_transformed(synth_local, SYNTH_ORIGIN, R_synth)
        mp.add_pack_transformed(drum_stands_local, KIT_ORIGIN, R_kit)
        mp.add_pack_transformed(mic_local, MIC_POS)

        stages[key] = mp.build()

    # Shared 16-band reactive backdrop EQ bar bank (jazz_lounge & festival_dome)
    # Recessed deeply behind the 7 LLM-tans' head zone so every face & hairstyle pops!
    eq_n, eq_segs = 16, 8
    eq_v, eq_t, eq_band, eq_frac, eq_dim = [], [], [], [], []
    vc = 0
    y0, step_y, seg_hy = 0.72, 0.34, 0.112
    for i in range(eq_n):
        u = (i - (eq_n - 1) * 0.5) / ((eq_n - 1) * 0.5)
        ex = u * 4.55
        ez = -3.45 + 0.58 * (u * u)
        eyaw = -u * 0.22
        cyw, syw = F32(math.cos(eyaw)), F32(math.sin(eyaw))
        for k in range(eq_segs):
            yc = y0 + k * step_y + seg_hy
            v = _BOX_VERTS.copy()
            v[:, 0] *= F32(0.160)
            v[:, 1] *= F32(seg_hy)
            v[:, 2] *= F32(0.060)
            vx = v[:, 0] * cyw + v[:, 2] * syw
            vz = -v[:, 0] * syw + v[:, 2] * cyw
            v[:, 0] = vx + F32(ex)
            v[:, 1] += F32(yc)
            v[:, 2] = vz + F32(ez)
            eq_v.append(v)
            eq_t.append(_BOX_TRIS + I32(vc))
            frac = (k + 0.5) / eq_segs
            # Deep silhouette contrast recess directly behind the 7 band members' heads!
            dim = 0.16 if (1.55 <= yc <= 2.75 and abs(u) < 0.80) else 0.90
            eq_band.extend([i] * 12)
            eq_frac.extend([frac] * 12)
            eq_dim.extend([dim] * 12)
            vc += 8

    eq_bank = (
        np.concatenate(eq_v, axis=0).astype(F32),
        np.concatenate(eq_t, axis=0).astype(I32),
        np.array(eq_band, I32),
        np.array(eq_frac, F32),
        np.array(eq_dim, F32),
    )

    # Overhead truss segments
    ta, tb = [], []

    def _add_truss(p0, p1, hh=0.14, hd=0.12, bays=8):
        a, b = np.asarray(p0, F32), np.asarray(p1, F32)
        d = b - a
        up, perp = np.array([0.0, hh, 0.0], F32), np.array([0.0, 0.0, hd], F32)
        for su in (-1.0, 1.0):
            for sp in (-1.0, 1.0):
                off = up * F32(su) + perp * F32(sp)
                ta.append((a + off).tolist())
                tb.append((b + off).tolist())
        for k in range(bays):
            q0 = a + d * F32(k / bays)
            q1 = a + d * F32((k + 1) / bays)
            if k % 2 == 0:
                ta.append((q0 - up + perp).tolist())
                tb.append((q1 + up + perp).tolist())
            else:
                ta.append((q0 + up + perp).tolist())
                tb.append((q1 - up + perp).tolist())

    _add_truss((-4.95, 4.35, -2.45), (4.95, 4.35, -2.45), bays=9)
    _add_truss((-4.85, 4.55, 0.95), (4.85, 4.55, 0.95), bays=8)
    truss_segs = (np.asarray(ta, F32), np.asarray(tb, F32))
    return stages, eq_bank, truss_segs


_STAGE_MESHES, _EQ_BANK, _TRUSS_SEGS = _build_stage_meshes()


# -----------------------------------------------------------------------------
# Fast Analytic Live Venue Backdrop & Glossy Concert Floor Renderer
# -----------------------------------------------------------------------------
def render_venue_backdrop(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look: dict,
    t: float,
    kick_env: float,
    pad_env: float,
    energy: float,
    mode: str = "blocks",
) -> None:
    """Fast analytic ray-plane concert venue background + glossy stage-lit floor."""
    style = look["style"]
    ux, uy, uz = cam.unnorm_rays()
    rx, ry, rz = cam.ray_dirs()
    cx, cy, cz = float(cam.pos[0]), float(cam.pos[1]), float(cam.pos[2])

    up_t = np.clip((ry + F32(0.08)) / F32(0.75), F32(0.0), F32(1.0))
    if style == "rooftop":
        low_m = np.clip(up_t * F32(2.2), F32(0.0), F32(1.0))
        hi_m = np.clip((up_t - F32(0.32)) / F32(0.68), F32(0.0), F32(1.0))
        sky = look["sky_hor"] * (F32(1.0) - low_m[..., None]) + look["sky_mid"] * low_m[..., None]
        sky = sky * (F32(1.0) - hi_m[..., None]) + look["sky_top"] * hi_m[..., None]
        sun_band = np.exp(-np.square((ry - F32(0.04)) * F32(7.5))) * np.exp(-np.square((rx + F32(0.22)) * F32(1.45)))
        sky = sky + look["sunset_glow"] * (sun_band[..., None] * F32(0.46 + 0.08 * pad_env))
        fb.rgb[:] = sky
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        az = np.arctan2(rx, -rz)
        b_u0, b_w, b_h = _ROOFTOP_BLDG
        in_b = (az[..., None] >= b_u0[None, None, :]) & (az[..., None] <= (b_u0 + b_w)[None, None, :])
        skyline_h = np.max(np.where(in_b, b_h[None, None, :], F32(-1.0)), axis=-1)
        hit_city = (rz < F32(-0.15)) & (ry < skyline_h) & (ry > F32(-0.12))
        if hit_city.any():
            cy_i, cx_i = np.nonzero(hit_city)
            au, el, sh = az[cy_i, cx_i], ry[cy_i, cx_i], skyline_h[cy_i, cx_i]
            edge = np.exp(-np.maximum(sh - el, F32(0.0)) * F32(45.0)) * F32(0.22)
            col = np.array([0.042, 0.044, 0.112], F32)[None, :] + look["sunset_glow"][None, :] * edge[:, None]
            wx_g = np.floor(au * F32(115.0)).astype(I32)
            wy_g = np.floor(el * F32(115.0)).astype(I32)
            fx_w = (au * F32(115.0)) % F32(1.0)
            fy_w = (el * F32(115.0)) % F32(1.0)
            in_win = (fx_w > F32(0.24)) & (fx_w < F32(0.74)) & (fy_w > F32(0.28)) & (fy_w < F32(0.76)) & (el > F32(0.01))
            h_hash = ((wx_g * I32(374761393) + wy_g * I32(668265263)) ^ (wx_g * I32(1274126177))) & I32(0xFF)
            lit_w = in_win & (h_hash < I32(72))
            if lit_w.any():
                warm = (h_hash[lit_w] & I32(3)) != 0
                w_col = np.where(
                    warm[:, None],
                    np.array([1.00, 0.80, 0.44], F32)[None, :],
                    np.array([0.46, 0.88, 1.00], F32)[None, :],
                )
                col[lit_w] = col[lit_w] + w_col * F32(0.46 + 0.14 * math.sin(t * 1.4))
            fb.rgb[cy_i, cx_i] = col
            fb.zbuf[cy_i, cx_i] = F32(42.0)
            fb.matbuf[cy_i, cx_i] = np.where(lit_w, U8(MAT_GLOW), U8(MAT_TERRAIN))

        st = fb.get_stamper()
        s_dirs, s_br, s_ph, s_tint = _ROOFTOP_STARS
        sx, sy, sd, sok = cam.project(cam.pos[None, :] + s_dirs * F32(65.0))
        if sok.any():
            si = np.flatnonzero(sok)
            tw = F32(0.62) + F32(0.38) * np.sin(F32(t * 2.1) + s_ph[si])
            palette_s = np.array([[1.00, 0.97, 0.90], [0.76, 0.90, 1.00], [1.00, 0.86, 0.92]], F32)
            st.soft_splat(fb, sx[si], sy[si], sd[si], np.full(len(si), F32(0.75), F32),
                          palette_s[s_tint[si]] * (s_br[si] * tw * F32(0.88))[:, None], additive=True, mat_id=MAT_STAR)

        b_pos, b_r, b_ci, b_ph = _ROOFTOP_BOKEH
        bx, by, bd, bok = cam.project(b_pos)
        if bok.any():
            bi = np.flatnonzero(bok)
            bpal = np.array([[1.00, 0.72, 0.34], [0.42, 0.86, 1.00], [1.00, 0.48, 0.72], [0.96, 0.88, 0.56]], F32)
            pulse = F32(0.24) + F32(0.12) * np.sin(F32(t * 1.6) + b_ph[bi]) + F32(0.10 * pad_env)
            r_px = np.clip(cam.pixel_radius(b_r[bi], bd[bi]), F32(1.4), F32(4.2))
            st.soft_splat(fb, bx[bi], by[bi], bd[bi], r_px, bpal[b_ci[bi]] * pulse[:, None], additive=True, mat_id=MAT_GLOW, depth_test=False)
    else:
        sky = look["sky_hor"] * (F32(1.0) - up_t[..., None]) + look["sky_top"] * up_t[..., None]
        if style == "arena":
            ribs = np.power(np.abs(np.sin(rx * F32(9.0))), F32(16.0)) * np.clip(ry * F32(2.2), F32(0.0), F32(1.0))
            sky = sky + look["spot_a"] * (ribs[..., None] * F32(0.14))
        fb.rgb[:] = sky
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

    # 2. Indoor Back Wall & Velvet Side Wings (jazz_lounge & festival_dome)
    if style in ("jazz", "arena"):
        hit_b = uz < F32(-1e-4)
        if hit_b.any():
            tb = np.where(hit_b, F32(ROOM_BACK_Z - cz) / np.minimum(uz, F32(-1e-4)), F32(1e9))
            wx = F32(cx) + tb * ux
            wy = F32(cy) + tb * uy
            in_b = hit_b & (tb > F32(cam.near)) & (tb < fb.zbuf) & (wy >= F32(-0.02)) & (wy <= F32(ROOM_CEIL_Y)) & (np.abs(wx) <= F32(ROOM_SIDE_X))
            if in_b.any():
                iy, ix = np.nonzero(in_b)
                px, py, zb = wx[iy, ix], wy[iy, ix], tb[iy, ix]
                if style == "jazz":
                    is_curt = np.abs(px) > F32(3.35)
                    slat_p = (px * F32(4.6)) % F32(1.0)
                    groove = (slat_p < F32(0.22)) | (slat_p > F32(0.92))
                    s_rnd = np.sin(np.clip((slat_p - F32(0.22)) / F32(0.70), F32(0.0), F32(1.0)) * F32(math.pi))
                    wood_c = np.where(
                        groove[:, None],
                        look["wall_groove"][None, :],
                        look["wall_base"][None, :] * F32(0.66) + look["wall_slat"][None, :] * (F32(0.72) * s_rnd[:, None]),
                    )
                    pleat = F32(0.5) + F32(0.5) * np.sin(px * F32(5.2) * F32(math.pi) + F32(0.25) * np.sin(py * F32(1.2)))
                    curt_c = look["curtain_a"][None, :] * (F32(1.0) - pleat[:, None]) + look["curtain_b"][None, :] * (pleat[:, None] * F32(1.12))
                    alb = np.where(is_curt[:, None], curt_c, wood_c)
                    d_c = np.hypot(px * F32(0.38), (py - F32(2.40)) * F32(0.65))
                    halo = np.exp(-d_c * d_c * F32(0.65)) * F32(0.82 + 0.14 * energy)
                    sc_l = np.exp(-(np.square((px + F32(3.0)) * F32(0.9)) + np.square((py - F32(2.7)) * F32(0.9)))) * F32(0.48)
                    sc_r = np.exp(-(np.square((px - F32(3.0)) * F32(0.9)) + np.square((py - F32(2.7)) * F32(0.9)))) * F32(0.48)
                    lit = alb * (look["amb_sky"] * F32(1.0) + look["spot_a"] * halo[:, None] + look["spot_b"] * F32(0.28))
                    lit = lit + look["spot_a"] * (sc_l + sc_r)[:, None] * F32(0.40)
                    rail = (np.abs(py - F32(3.82)) < F32(0.055)) & (~is_curt)
                    lit = np.where(rail[:, None], look["trim_col"] * F32(0.68), lit)
                    fb.matbuf[iy, ix] = np.where(rail, U8(MAT_METAL), U8(MAT_WOOD))
                else:
                    grid_u = np.abs(((px * F32(1.8)) % F32(1.0)) - F32(0.5)) * F32(2.0)
                    grid_v = np.abs(((py * F32(1.8)) % F32(1.0)) - F32(0.5)) * F32(2.0)
                    seam = np.maximum(grid_u, grid_v) > F32(0.88)
                    alb = np.where(seam[:, None], look["wall_groove"][None, :], look["wall_slat"][None, :])
                    aura_l = np.exp(-(np.square((px + F32(2.8)) * F32(0.48)) + np.square((py - F32(2.4)) * F32(0.55))))
                    aura_r = np.exp(-(np.square((px - F32(2.8)) * F32(0.48)) + np.square((py - F32(2.4)) * F32(0.55))))
                    lit = alb * (look["amb_sky"] * F32(1.0) + look["spot_a"] * (aura_l[:, None] * F32(1.08)) + look["spot_b"] * (aura_r[:, None] * F32(1.08)))
                    fb.matbuf[iy, ix] = U8(MAT_METAL)
                edge_v = np.clip(F32(1.0) - np.square(px * F32(0.115)), F32(0.24), F32(1.0))
                fb.rgb[iy, ix] = lit * edge_v[:, None]
                fb.zbuf[iy, ix] = zb

    # 3. Glossy Reflective Concert Venue Floor (y = 0)
    hit_f = uy < F32(-1e-4)
    if hit_f.any():
        tf = np.where(hit_f, F32(-cy) / np.minimum(uy, F32(-1e-4)), F32(1e9))
        wx = F32(cx) + tf * ux
        wz = F32(cz) + tf * uz
        in_f = hit_f & (tf > F32(cam.near)) & (tf < fb.zbuf) & (np.abs(wx) <= F32(12.5)) & (wz >= F32(ROOM_BACK_Z - 1.5)) & (wz <= F32(14.0))
        if in_f.any():
            fy, fx = np.nonzero(in_f)
            px, pz, zt = wx[fy, fx], wz[fy, fx], tf[fy, fx]
            plank = (np.floor(px * F32(2.4)).astype(I32) & 1) == 0
            base = np.where(plank[:, None], look["floor_a"][None, :], look["floor_b"][None, :])
            sp1 = np.exp(-(np.square((px + F32(2.2)) * F32(0.42)) + np.square((pz - F32(2.4)) * F32(0.36))))
            sp2 = np.exp(-(np.square((px - F32(0.1)) * F32(0.44)) + np.square((pz - F32(2.6)) * F32(0.34))))
            sp3 = np.exp(-(np.square((px - F32(2.3)) * F32(0.42)) + np.square((pz - F32(2.4)) * F32(0.36))))
            refl = (
                look["spot_a"][None, :] * (sp1[:, None] * F32(0.38))
                + look["spot_d"][None, :] * (sp2[:, None] * F32(0.44 + 0.14 * kick_env))
                + look["spot_b"][None, :] * (sp3[:, None] * F32(0.38))
            )
            if style == "arena":
                gx = np.abs(((px * F32(0.9)) % F32(1.0)) - F32(0.5))
                gz = np.abs(((pz * F32(0.9)) % F32(1.0)) - F32(0.5))
                grid = ((gx > F32(0.47)) | (gz > F32(0.47))).astype(F32) * np.exp(-np.maximum(pz - F32(1.8), F32(0.0)) * F32(0.22))
                refl = refl + look["stage_lip"][None, :] * (grid[:, None] * F32(0.22))
            fade = np.exp(-np.maximum(zt - F32(5.5), F32(0.0)) * F32(0.09))
            fb.rgb[fy, fx] = (base * (look["amb_gnd"] * F32(2.4) + F32(0.55) * refl) + refl * F32(0.38)) * fade[:, None]
            fb.zbuf[fy, fx] = zt
            fb.matbuf[fy, fx] = U8(MAT_ROAD)


# -----------------------------------------------------------------------------
# Combined Static Stage + Fixed Instruments + Reactive Backdrop EQ + Fairy Lights
# -----------------------------------------------------------------------------
def draw_concert_stage(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look_key: str,
    look: dict,
    light_dir: np.ndarray,
    light_col: np.ndarray,
    point_lights: list,
    fft_bands: np.ndarray,
    energy: float,
    kick_env: float,
    t: float,
    mode: str = "blocks",
) -> None:
    """Single batched draw for tiered stage + piano + synth + drum stands + mic stand, plus EQ & lights."""
    vs, ts, cs, ms, es = _STAGE_MESHES[look_key]
    rasterize_triangles(
        fb, cam, vs, ts, cs, mat_ids=ms,
        light_dir=light_dir, light_col=light_col,
        amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
        point_lights=point_lights[:1], emissive=es, spec_strength=0.40,
    )

    style = look["style"]
    # Reactive 16-band backdrop EQ wall for indoor venues (skip on rooftop so sunset skyline shines!)
    if style != "rooftop":
        ev, et, e_band, e_frac, e_dim = _EQ_BANK
        gain = 0.46 if style == "jazz" else 0.96
        bands = np.asarray(fft_bands, F32)
        if bands.size < 16:
            bands = np.resize(bands, 16)
        levels = np.clip(bands[e_band] * F32(0.86 + 0.28 * energy), F32(0.08), F32(1.0))
        lit_mask = e_frac <= levels + F32(0.04)
        if lit_mask.any():
            sel = np.flatnonzero(lit_mask)
            fr = e_frac[sel]
            c_lo, c_mid, c_hi = look["eq_lo"][None, :], look["eq_mid"][None, :], look["eq_hi"][None, :]
            t1 = np.clip(fr * F32(2.0), F32(0.0), F32(1.0))[:, None]
            t2 = np.clip((fr - F32(0.5)) * F32(2.0), F32(0.0), F32(1.0))[:, None]
            bar_c = np.where((fr < F32(0.5))[:, None], c_lo * (F32(1.0) - t1) + c_mid * t1, c_mid * (F32(1.0) - t2) + c_hi * t2)
            bar_c = bar_c * (e_dim[sel, None] * F32(gain * (0.86 + 0.24 * kick_env)))
            rasterize_triangles(
                fb, cam, ev, et[sel], bar_c, mat_ids=MAT_GLOW,
                light_dir=light_dir, light_col=light_col,
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
                emissive=bar_c * F32(0.82), spec_strength=0.05,
            )

        ta, tb = _TRUSS_SEGS
        truss_c = hex_rgb("#262b3d") if style == "arena" else hex_rgb("#2c221c")
        draw_line_3d(fb, cam, ta, tb, truss_c, width_px=1.0, mat_id=MAT_METAL, alpha=0.85)
    else:
        # Swaying warm fairy string lights draped across the starlight rooftop!
        f_pts, f_ph = _ROOFTOP_FAIRY
        pts = f_pts.copy()
        pts[:, 0] += F32(0.055) * np.sin(F32(t * 1.45) + f_ph)
        pts[:, 1] += F32(0.025) * np.cos(F32(t * 1.85) + f_ph)
        cord_a, cord_b = [], []
        idx0 = 0
        for cnt in (15, 13, 11):
            for k in range(cnt - 1):
                cord_a.append(pts[idx0 + k])
                cord_b.append(pts[idx0 + k + 1])
            idx0 += cnt
        draw_line_3d(fb, cam, np.asarray(cord_a, F32), np.asarray(cord_b, F32), hex_rgb("#2a2636"), width_px=0.8, mat_id=MAT_METAL, alpha=0.65)
        fx, fy, fd, fok = cam.project(pts)
        if fok.any():
            fi = np.flatnonzero(fok)
            tw = F32(0.84) + F32(0.20) * np.sin(F32(t * 2.8) + f_ph[fi]) + F32(0.14 * energy)
            warm_bulb = np.array([1.15, 0.88, 0.44], F32)[None, :] * tw[:, None]
            st = fb.get_stamper()
            st.soft_splat(fb, fx[fi], fy[fi], fd[fi], np.clip(cam.pixel_radius(F32(0.13), fd[fi]), F32(1.2), F32(3.0)), warm_bulb * F32(0.55), additive=True, mat_id=MAT_GLOW)
            st.soft_splat(fb, fx[fi], fy[fi], fd[fi] - F32(0.03), np.clip(cam.pixel_radius(F32(0.055), fd[fi]), F32(0.6), F32(1.3)), np.array([1.2, 1.1, 0.85], F32)[None, :] * tw[:, None], additive=True, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Dynamic Drum Kit (1 Batched Mesh Call for Kick+Snare+Toms + 1 for Cymbals!)
# -----------------------------------------------------------------------------
class BandDrumKit3D:
    """Ultra-fast batched 3D drum kit (static stands live in _STAGE_MESHES!)."""

    def __init__(self) -> None:
        self.origin = KIT_ORIGIN.copy()
        self.R_kit = rot_y(KIT_YAW)
        self.loc = {
            "kick": np.array([0.00, 0.34, 0.06], F32),
            "snare": np.array([-0.38, 0.66, -0.22], F32),
            "tom_hi": np.array([-0.18, 0.80, -0.02], F32),
            "tom_mid": np.array([0.18, 0.78, 0.00], F32),
            "tom_floor": np.array([0.52, 0.48, -0.20], F32),
            "hihat": np.array([-0.72, 0.90, -0.18], F32),
            "crash": np.array([-0.68, 1.28, 0.08], F32),
            "ride": np.array([0.68, 1.16, 0.02], F32),
        }
        self._R_snare = rot_x(-0.10)
        self._R_toms = (rot_euler(0.14, -0.24, -0.08), rot_euler(-0.14, -0.22, 0.08), rot_x(-0.05))

        # Prebuild compact drum & cymbal meshes per venue palette
        self._meshes: dict[str, dict] = {}
        for key, look in LOOKS.items():
            sh, hd, ch_c, cy, cy_hi = look["drum_shell"], look["drum_head"], look["chrome"], look["cymbal"], look["cymbal_hi"]
            # Kick drum + fiery cat emblem baked onto front resonant head!
            kmp = MeshPack()
            vk, tk, ck, mk = build_cylinder_mesh(0.33, 0.40, n_seg=10, axis="z", shell_col=sh, top_col=hd, bot_col=hd * F32(0.8), rim_col=ch_c)
            kmp.add_mesh(vk, tk, ck, mk)
            kmp.add_cylinder(0.0, 0.02, 0.214, 0.11, 0.016, n_seg=8, axis="z", shell_col=hex_rgb("#ff6818"), top_col=hex_rgb("#ff6818"), mat=MAT_GLOW, emissive=0.30)
            kmp.add_cylinder(0.0, 0.02, 0.224, 0.060, 0.014, n_seg=8, axis="z", shell_col=hex_rgb("#ffe04a"), top_col=hex_rgb("#ffe04a"), mat=MAT_GLOW, emissive=0.45)

            self._meshes[key] = {
                "kick": kmp.build(),
                "snare": build_cylinder_mesh(0.185, 0.135, n_seg=10, axis="y", shell_col=ch_c, top_col=hd * F32(1.04), rim_col=ch_c, shell_mat=MAT_METAL),
                "tom_hi": build_cylinder_mesh(0.145, 0.16, n_seg=8, axis="y", shell_col=sh * F32(1.08), top_col=hd, rim_col=ch_c),
                "tom_mid": build_cylinder_mesh(0.155, 0.175, n_seg=8, axis="y", shell_col=sh, top_col=hd, rim_col=ch_c),
                "tom_floor": build_cylinder_mesh(0.20, 0.34, n_seg=8, axis="y", shell_col=sh * F32(0.95), top_col=hd, rim_col=ch_c),
                "hihat": build_cymbal_mesh(0.195, n_seg=10, bow_col=cy, bell_col=cy_hi),
                "crash": build_cymbal_mesh(0.285, n_seg=10, bow_col=cy * F32(1.06), bell_col=cy_hi),
                "ride": build_cymbal_mesh(0.305, n_seg=10, bow_col=cy * F32(0.98), bell_col=cy_hi),
            }

        self.crash_wobble = 0.0
        self.crash_vel = 0.0
        self.ride_wobble = 0.0
        self.ride_vel = 0.0
        self.crash_flash = 0.0
        self.snare_flash = 0.0
        self.tom_flash = 0.0

    def to_world(self, local_pt) -> np.ndarray:
        return (self.origin + self.R_kit @ v3(local_pt)).astype(F32)

    def strike(self, crash: float = 0.0, ride: float = 0.0, snare: float = 0.0, tom: float = 0.0) -> None:
        if crash > 0.0:
            self.crash_vel += 5.2 * crash
            self.crash_flash = max(self.crash_flash, min(1.0, crash))
        if ride > 0.0:
            self.ride_vel += 3.8 * ride
        if snare > 0.0:
            self.snare_flash = max(self.snare_flash, min(1.0, snare))
        if tom > 0.0:
            self.tom_flash = max(self.tom_flash, min(1.0, tom))

    def step(self, dt: float) -> None:
        dt_c = min(0.05, max(0.0, float(dt)))
        self.crash_vel += (-48.0 * self.crash_wobble - 4.4 * self.crash_vel) * dt_c
        self.crash_wobble = max(-0.38, min(0.38, self.crash_wobble + self.crash_vel * dt_c))
        self.ride_vel += (-44.0 * self.ride_wobble - 4.8 * self.ride_vel) * dt_c
        self.ride_wobble = max(-0.30, min(0.30, self.ride_wobble + self.ride_vel * dt_c))
        dec = math.exp(-dt_c * 9.5)
        self.crash_flash *= math.exp(-dt_c * 6.5)
        self.snare_flash *= dec
        self.tom_flash *= dec

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look_key: str,
        look: dict,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        kick_env: float,
        snare_env: float,
        hat_env: float,
        break_env: float,
        t: float,
    ) -> None:
        sx_c, _, _, ok = cam.project(self.origin + np.array([0.0, 0.75, 0.0], F32))
        if not bool(ok) or float(sx_c) < -fb.W * 0.40 or float(sx_c) > fb.W * 1.40:
            return

        m = self._meshes[look_key]
        R_k = self.R_kit
        orig = self.origin
        amb_s, amb_g = look["amb_sky"], look["amb_gnd"]

        def _xf(verts, lp, R_loc=None, s_xyz=None):
            v = verts * np.asarray(s_xyz, F32)[None, :] if s_xyz is not None else verts
            if R_loc is not None:
                v = v @ R_loc.T
            return ((v + lp[None, :]) @ R_k.T + orig[None, :]).astype(F32)

        # Batch 1: Flexing Kick + Snare + 3 Toms in ONE single rasterize_triangles call!
        bp = MeshPack()
        vk, tk, ck, mk, ek = m["kick"]
        kf, ks = 1.0 + 0.09 * kick_env, 1.0 - 0.025 * kick_env
        bp.add_mesh(_xf(vk, self.loc["kick"], s_xyz=(kf, kf, ks)), tk, ck, mk, emissive=ek * F32(1.0 + 0.45 * kick_env) + ck * F32(0.06 * kick_env))

        vs, ts, cs, ms = m["snare"]
        sn_p = self.loc["snare"] + np.array([0.0, -0.022 * snare_env + 0.012 * snare_env * math.sin(t * 70.0), 0.0], F32)
        bp.add_mesh(_xf(vs, sn_p, R_loc=self._R_snare), ts, cs, ms, emissive=F32(0.24 * max(self.snare_flash, snare_env * 0.65)))

        for (tname, trot) in zip(("tom_hi", "tom_mid", "tom_floor"), self._R_toms):
            vt, tt, ct, mt = m[tname]
            tp = self.loc[tname] + np.array([0.0, -0.018 * self.tom_flash, 0.0], F32)
            bp.add_mesh(_xf(vt, tp, R_loc=trot), tt, ct, mt, emissive=F32(0.18 * self.tom_flash))

        dv, dt_i, dc, dm, de = bp.build()
        rasterize_triangles(
            fb, cam, dv, dt_i, dc, mat_ids=dm,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_s, amb_gnd=amb_g,
            spec_strength=0.52, emissive=de,
        )

        # Batch 2: Double-sided wobbling brass Cymbals (Hi-hat, Crash, Ride) in ONE call!
        cp = MeshPack()
        vh, th_i, ch_c, mh = m["hihat"]
        cp.add_mesh(_xf(vh, self.loc["hihat"] + np.array([0.0, 0.012 + 0.036 * hat_env, 0.0], F32)), th_i, ch_c, mh, emissive=F32(0.14 + 0.30 * hat_env))
        vc, tc_i, cc, mc = m["crash"]
        cp.add_mesh(_xf(vc, self.loc["crash"], R_loc=rot_euler(0.0, -0.14 + self.crash_wobble, 0.14 + 0.45 * self.crash_wobble)), tc_i, cc, mc, emissive=F32(0.14 + 0.46 * self.crash_flash))
        vr, tr_i, cr_c, mr = m["ride"]
        cp.add_mesh(_xf(vr, self.loc["ride"], R_loc=rot_euler(0.0, -0.14 + self.ride_wobble, -0.14 - 0.40 * self.ride_wobble)), tr_i, cr_c, mr, emissive=F32(0.10 + 0.24 * break_env))

        cv_m, ct_m, cc_m, cm_m, ce_m = cp.build()
        rasterize_triangles(
            fb, cam, cv_m, ct_m, cc_m, mat_ids=cm_m, cull_back=False,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_s, amb_gnd=amb_g,
            spec_strength=0.92, spec_power=12.0, emissive=ce_m,
        )

        # Brass cymbal & snare impact flashes
        if self.crash_flash > 0.18 or snare_env > 0.50:
            st = fb.get_stamper()
            if self.crash_flash > 0.18:
                cx_s, cy_s, cd_s, cok = cam.project(self.to_world(self.loc["crash"]))
                if bool(cok):
                    st.soft_splat(fb, cx_s, cy_s, cd_s - F32(0.05), cam.pixel_radius(0.20, cd_s),
                                  look["cymbal_hi"] * F32(self.crash_flash * 0.80), additive=True, mat_id=MAT_GLOW)
            if snare_env > 0.50:
                sx_s, sy_s, sd_s, sok = cam.project(self.to_world(self.loc["snare"] + np.array([0.0, 0.08, 0.0], F32)))
                if bool(sok):
                    st.soft_splat(fb, sx_s, sy_s, sd_s - F32(0.05), cam.pixel_radius(0.15, sd_s),
                                  np.array([1.15, 0.96, 0.64], F32) * F32(snare_env * 0.60), additive=True, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Dynamic FX for Grand Piano (Harp Strings + Keys) & Synth (Holographic Wave + Pads)
# -----------------------------------------------------------------------------
class PianoAndSynthFX3D:
    """Lightweight audio-reactive strings, rippling piano keys, synth wave & pulsing pads."""

    def __init__(self) -> None:
        R_p = rot_y(PIANO_YAW)
        sa, sb = [], []
        for k in range(7):
            u = k / 6.0
            p0 = np.array([-0.44 + u * 0.86, 0.945, -0.02], F32)
            p1 = np.array([-0.36 + u * 0.54, 0.945, 0.84 - u * 0.38], F32)
            sa.append(PIANO_ORIGIN + R_p @ p0)
            sb.append(PIANO_ORIGIN + R_p @ p1)
        self._strings_a = np.asarray(sa, F32)
        self._strings_b = np.asarray(sb, F32)

        kpts = []
        for k in range(12):
            kx = -0.48 + (k / 11.0) * 0.96
            kpts.append(PIANO_ORIGIN + R_p @ np.array([kx, 0.766, -0.37], F32))
        self._key_pts = np.asarray(kpts, F32)

        R_s = rot_y(SYNTH_YAW)
        self._R_pan = R_s @ rot_y(-0.36)
        self._pan_c = SYNTH_ORIGIN + R_s @ np.array([0.66, 1.18, -0.045], F32)
        lpts = []
        for k in range(5):
            lpts.append(SYNTH_ORIGIN + R_s @ np.array([-0.40 + k * 0.20, 0.835, 0.10], F32))
        for k in range(5):
            lpts.append(SYNTH_ORIGIN + R_s @ np.array([-0.34 + k * 0.17, 1.075, -0.02], F32))
        self._pad_pts = np.asarray(lpts, F32)

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        chord_root_midi: int,
        waveform: np.ndarray,
        lead_env: float,
        pad_env: float,
        fx_env: float,
        t: float,
    ) -> None:
        st = fb.get_stamper()
        # 1. Piano golden harp strings & illuminated rippling chord keys
        sx_p, _, _, ok_p = cam.project(PIANO_ORIGIN + np.array([0.0, 0.85, 0.0], F32))
        if bool(ok_p) and -fb.W * 0.40 <= float(sx_p) <= fb.W * 1.40:
            str_col = hex_rgb("#ffe47c") * F32(0.92 + 0.35 * pad_env + 0.25 * lead_env)
            draw_line_3d(fb, cam, self._strings_a, self._strings_b, str_col, width_px=1.0, mat_id=MAT_GLOW, additive=False)
            root = int(chord_root_midi) % 12
            chord_tones = (root, (root + 3) % 12, (root + 7) % 12, (root + 10) % 12)
            sweep = int((t * 6.5) % 12)
            kx, ky, kd, kok = cam.project(self._key_pts)
            sel_k = [i for i in range(12) if bool(kok[i]) and (i in chord_tones or (i == sweep and lead_env > 0.18))]
            if sel_k:
                gain = F32(0.45 + 0.55 * max(lead_env, pad_env))
                cols = np.array(
                    [([0.45, 0.82, 1.35] if i in chord_tones else [1.28, 0.98, 0.45]) for i in sel_k],
                    F32,
                ) * gain
                ia = np.array(sel_k, I32)
                st.soft_splat(fb, kx[ia], ky[ia], kd[ia] - F32(0.03), cam.pixel_radius(F32(0.08), kd[ia]), cols, additive=True, mat_id=MAT_GLOW)

        # 2. Neon-chan's holographic synth waveform & pulsing cyan/magenta pads
        sx_s, _, _, ok_s = cam.project(SYNTH_ORIGIN + np.array([0.0, 0.95, 0.0], F32))
        if bool(ok_s) and -fb.W * 0.40 <= float(sx_s) <= fb.W * 1.40:
            wf = np.asarray(waveform, F32)
            n_w = 10
            xs = np.linspace(-0.19, 0.19, n_w, dtype=F32)
            if wf.size >= n_w:
                ys = wf[np.linspace(0, wf.size - 1, n_w).astype(I32)] * F32(0.10 * (0.65 + 0.85 * pad_env + 0.55 * fx_env))
            else:
                ys = np.sin(xs * F32(18.0) + F32(t * 9.0)) * F32(0.08)
            w_pts = self._pan_c[None, :] + (np.stack((xs, ys, np.zeros(n_w, F32)), axis=-1) @ self._R_pan.T)
            draw_line_3d(fb, cam, w_pts[:-1], w_pts[1:], hex_rgb("#48f8ff") * F32(0.95 + 0.45 * pad_env),
                         width_px=1.3, mat_id=MAT_GLOW, additive=True, glow=0.50)
            px, py, pd, pok = cam.project(self._pad_pts)
            a_lo, a_hi = int((t * 5.2) % 5), int((t * 3.8 + 2.0) % 5)
            sel_p = [i for i in range(10) if bool(pok[i]) and (i == a_lo or i - 5 == a_hi or pad_env > 0.48)]
            if sel_p:
                gain = F32(0.45 + 0.55 * max(pad_env, fx_env))
                cols = np.array([([1.25, 0.42, 1.15] if i >= 5 else [0.32, 1.15, 1.35]) for i in sel_p], F32) * gain
                ia = np.array(sel_p, I32)
                st.soft_splat(fb, px[ia], py[ia], pd[ia] - F32(0.03), cam.pixel_radius(F32(0.08), pd[ia]), cols, additive=True, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Batched Handheld Instruments: Guitar (Mini), Keytar (Gemma), Bass (Kimi), Violin (Inky)
# -----------------------------------------------------------------------------
class HandheldInstruments3D:
    """Packs all visible handheld instruments into 1 single rasterize_triangles call + 1 batched line call!"""

    def __init__(self) -> None:
        self._guitar = self._build_electric_guitar()
        self._bass = self._build_electric_bass()
        self._keytar = self._build_keytar()
        self._violin = self._build_electric_violin()
        ang = np.linspace(0.0, math.tau, 15, dtype=F32)
        self._ring_ca = np.cos(ang)
        self._ring_sa = np.sin(ang)

    def _build_electric_guitar(self):
        """Mini-chan's sleek crisp Black/White/Teal electric lead guitar (compact ergonomic proportions!)."""
        mp = MeshPack()
        blk = hex_rgb("#111520")
        wht = hex_rgb("#f4f9ff")
        teal = hex_rgb("#24f2e4")
        ebony = hex_rgb("#191b26")
        chrome = hex_rgb("#d6e0ec")

        # Sleek contoured black solid-body with crisp snowy-white upper horn & glowing teal accents!
        mp.add_box(0.05, -0.02, 0.0, 0.19, 0.135, 0.026, blk, mat=MAT_METAL)
        mp.add_box(-0.07, 0.07, 0.004, 0.10, 0.068, 0.022, wht, roll=0.20, mat=MAT_METAL, emissive=0.14)
        mp.add_box(0.08, -0.08, 0.004, 0.13, 0.058, 0.024, wht, roll=-0.10, mat=MAT_METAL, emissive=0.14)
        # Luminous teal humbucker pickups & teal lower contour!
        mp.add_box(0.02, 0.00, 0.032, 0.026, 0.082, 0.010, teal, mat=MAT_GLOW, emissive=0.95)
        mp.add_box(0.10, -0.01, 0.032, 0.025, 0.078, 0.010, teal, mat=MAT_GLOW, emissive=0.92)
        mp.add_box(0.17, -0.01, 0.031, 0.022, 0.070, 0.012, chrome, mat=MAT_METAL)
        # Compact sleek neck + angled teal-tipped headstock
        mp.add_box(-0.36, 0.01, 0.002, 0.25, 0.028, 0.016, ebony, mat=MAT_WOOD)
        mp.add_box(-0.65, 0.028, 0.004, 0.082, 0.038, 0.014, blk, roll=0.16, mat=MAT_METAL)
        mp.add_box(-0.69, 0.045, 0.012, 0.042, 0.015, 0.012, teal, roll=0.16, mat=MAT_GLOW, emissive=0.92)
        return mp.build()

    def _build_electric_bass(self):
        """Kimi-chan's sleek monochrome jet-black & pure snow-white piped electric bass guitar!"""
        mp = MeshPack()
        blk = hex_rgb("#11131b")
        wht = hex_rgb("#f6f9ff")
        silver = hex_rgb("#dbe4f6")
        ebony = hex_rgb("#1a1c26")

        mp.add_box(0.05, -0.02, 0.0, 0.21, 0.145, 0.028, blk, mat=MAT_METAL)
        mp.add_box(0.03, 0.00, 0.028, 0.16, 0.105, 0.010, wht, mat=MAT_TERRAIN, emissive=0.18)
        mp.add_box(0.05, 0.132, 0.004, 0.17, 0.014, 0.030, wht, mat=MAT_GLOW, emissive=0.30)
        mp.add_box(0.05, -0.170, 0.004, 0.17, 0.014, 0.030, wht, mat=MAT_GLOW, emissive=0.30)
        mp.add_box(0.02, 0.00, 0.042, 0.030, 0.086, 0.010, silver, mat=MAT_GLOW, emissive=0.62)
        mp.add_box(0.15, -0.01, 0.040, 0.026, 0.076, 0.012, silver, mat=MAT_METAL)
        mp.add_box(-0.42, 0.01, 0.002, 0.30, 0.030, 0.017, ebony, mat=MAT_WOOD)
        mp.add_box(-0.42, 0.042, 0.008, 0.29, 0.008, 0.010, wht, mat=MAT_GLOW, emissive=0.22)
        mp.add_box(-0.77, 0.022, 0.004, 0.092, 0.044, 0.015, blk, roll=0.14, mat=MAT_METAL)
        mp.add_box(-0.77, 0.062, 0.010, 0.072, 0.014, 0.014, silver, roll=0.14, mat=MAT_METAL, emissive=0.16)
        return mp.build()

    def _build_keytar(self):
        """Gemma-chan's pure pearl-white, electric sky-cyan & hot-pink concert lead keytar!"""
        mp = MeshPack()
        pearl = hex_rgb("#f4f9ff")
        navy = hex_rgb("#1c2540")
        cyan = hex_rgb("#34dcff")
        pink = hex_rgb("#ff54c4")

        mp.add_box(0.03, 0.00, 0.0, 0.25, 0.115, 0.028, pearl, mat=MAT_METAL, emissive=0.18)
        mp.add_box(0.05, -0.048, 0.028, 0.22, 0.046, 0.012, navy, mat=MAT_METAL)
        # Vivid glowing sky-cyan upper LED rail & hot-pink lower LED rail!
        mp.add_box(0.03, 0.118, 0.010, 0.25, 0.018, 0.024, cyan, mat=MAT_GLOW, emissive=0.95)
        mp.add_box(0.03, -0.115, 0.010, 0.24, 0.016, 0.022, pink, mat=MAT_GLOW, emissive=0.95)
        # Crisp illuminated white/cyan keybed
        mp.add_box(0.05, -0.022, 0.038, 0.20, 0.036, 0.010, hex_rgb("#e8fcff"), mat=MAT_GLOW, emissive=0.45)
        # Ribbon controller grip neck
        mp.add_box(-0.34, 0.025, 0.0, 0.16, 0.038, 0.022, navy, roll=0.06, mat=MAT_METAL)
        mp.add_box(-0.34, 0.025, 0.022, 0.14, 0.016, 0.010, cyan, roll=0.06, mat=MAT_GLOW, emissive=0.95)
        return mp.build()

    def _build_electric_violin(self):
        """Inky's luminous amethyst-violet trimmed sculptural electric violin."""
        mp = MeshPack()
        ebony = hex_rgb("#13111c")
        violet = hex_rgb("#b068ff")
        violet_hi = hex_rgb("#e2c4ff")
        silver = hex_rgb("#dce2f4")

        mp.add_box(0.04, 0.00, 0.0, 0.15, 0.088, 0.020, ebony, mat=MAT_METAL)
        mp.add_box(0.04, 0.092, 0.006, 0.145, 0.016, 0.022, violet, mat=MAT_GLOW, emissive=0.95)
        mp.add_box(0.04, -0.092, 0.006, 0.145, 0.016, 0.022, violet, mat=MAT_GLOW, emissive=0.95)
        mp.add_box(0.13, 0.00, 0.022, 0.044, 0.026, 0.012, violet_hi, mat=MAT_GLOW, emissive=0.75)
        mp.add_box(0.03, 0.00, 0.026, 0.012, 0.050, 0.016, silver, mat=MAT_METAL)
        mp.add_box(-0.22, 0.00, 0.006, 0.18, 0.020, 0.014, ebony, mat=MAT_WOOD)
        mp.add_box(-0.42, 0.01, 0.006, 0.040, 0.026, 0.015, violet, mat=MAT_GLOW, emissive=0.85)
        return mp.build()

    def draw_batch(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        items: list[tuple],
        inky_info: tuple | None,
        pad_env: float,
        lead_env: float,
        t: float,
    ) -> None:
        """Render all visible handheld instruments in ONE rasterize_triangles call + ONE batched line call!"""
        mp = MeshPack()
        la, lb, lc = [], [], []
        has_any = False

        for kind, anchor, yaw, tilt_roll, pitch, sc, glow_boost in items:
            mesh = self._guitar if kind == "guitar" else (self._bass if kind == "bass" else self._keytar)
            v, tr, c, m, e = mesh
            R = rot_euler(yaw, pitch, tilt_roll)
            vw = ((v * F32(sc)) @ R.T + anchor[None, :]).astype(F32)
            mp.add_mesh(vw, tr, c, m, emissive=e * F32(0.85 + 0.70 * glow_boost))
            has_any = True
            if kind in ("guitar", "bass"):
                p0 = anchor + R @ (np.array([0.14, 0.00, 0.042], F32) * F32(sc))
                p1 = anchor + R @ (np.array([-0.60 if kind == "guitar" else -0.72, 0.02, 0.022], F32) * F32(sc))
                scol = hex_rgb("#9efcf6") if kind == "guitar" else hex_rgb("#f0f5ff")
                la.append(p0)
                lb.append(p1)
                lc.append(scol * F32(0.75 + 0.35 * glow_boost))

        if inky_info is not None:
            inky_pos, inky_yaw, sc_in = inky_info
            R_i = rot_y(inky_yaw)
            sway = 0.07 * math.sin(t * 2.8)
            # Positioned cleanly at Inky's shoulder/chin edge so her face & amethyst eyes stay 100% clear!
            v_anchor = inky_pos + F32(sc_in) * (R_i @ np.array([-0.19, 1.15 + 0.025 * math.sin(t * 4.0), 0.24], F32))
            R_v = R_i @ rot_euler(-0.48, -0.14 + sway, 0.20)
            vv, vt, vc, vm, ve = self._violin
            vw = ((vv * F32(sc_in * 0.98)) @ R_v.T + v_anchor[None, :]).astype(F32)
            mp.add_mesh(vw, vt, vc, vm, emissive=ve * F32(0.88 + 0.65 * max(pad_env, lead_env)))
            has_any = True

            # Graceful diagonal luminous violin bow gliding smoothly BELOW her face!
            bow_slide = 0.22 * math.sin(t * (3.5 + 2.4 * lead_env))
            bridge_w = v_anchor + R_v @ (np.array([0.02, 0.0, 0.040], F32) * F32(sc_in))
            bow_dir = R_v @ normalize3((0.76, 0.50, 0.42))
            la.append(bridge_w + bow_dir * F32(-0.24 + bow_slide))
            lb.append(bridge_w + bow_dir * F32(+0.32 + bow_slide))
            lc.append(hex_rgb("#e6d0ff") * F32(0.95 + 0.35 * pad_env))

            # Expanding luminous amethyst-violet ink ripples around Inky's ink puddle!
            ca, sa = self._ring_ca, self._ring_sa
            for k in range(2):
                ph = (t * 0.62 + k * 0.5) % 1.0
                rad = 0.24 + ph * 0.36
                fade = (1.0 - ph) * (0.60 + 0.55 * max(pad_env, lead_env))
                rcol = hex_rgb("#b472ff") * F32(fade)
                rx = INK_POOL_POS[0] + ca * F32(rad)
                ry = np.full(len(ca), INK_POOL_POS[1] + F32(0.016), F32)
                rz = INK_POOL_POS[2] + sa * F32(rad * 0.92)
                pts = np.stack((rx, ry, rz), axis=-1)
                for seg_i in range(len(ca) - 1):
                    la.append(pts[seg_i])
                    lb.append(pts[seg_i + 1])
                    lc.append(rcol)

            if pad_env > 0.24 or lead_env > 0.24:
                bx, by, bd, bok = cam.project(bridge_w)
                if bool(bok):
                    fb.get_stamper().soft_splat(
                        fb, bx, by, bd - F32(0.03), cam.pixel_radius(0.095, bd),
                        hex_rgb("#c484ff") * F32(0.55 + 0.45 * max(pad_env, lead_env)),
                        additive=True, mat_id=MAT_GLOW,
                    )

        if has_any:
            bv, bt, bc, bm, be = mp.build()
            rasterize_triangles(
                fb, cam, bv, bt, bc, mat_ids=bm,
                light_dir=light_dir, light_col=light_col,
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
                emissive=be, spec_strength=0.60,
            )
        if la:
            draw_line_3d(
                fb, cam, np.asarray(la, F32), np.asarray(lb, F32), np.asarray(lc, F32),
                width_px=1.1, mat_id=MAT_GLOW, additive=True, glow=0.40,
            )


# -----------------------------------------------------------------------------
# Volumetric Overhead Multi-Color Stage Spotlights & Floating Musical Notes
# -----------------------------------------------------------------------------
def draw_stage_spotlights(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look: dict,
    t: float,
    energy: float,
    kick_env: float,
    is_drop: bool,
    mode: str = "blocks",
) -> None:
    """Lush volumetric multi-color overhead spotlights sweeping gently over the live band!"""
    style = look["style"]
    sw1 = 0.52 * math.sin(t * 0.72)
    sw2 = 0.48 * math.cos(t * 0.64 + 1.1)
    boost = (1.16 if is_drop else 0.92) * (0.88 + 0.24 * energy + 0.14 * kick_env)
    base_i = (0.145 if mode == "blocks" else 0.085) * boost

    if style == "rooftop":
        beams = (
            ((-4.7, 3.95, 0.4), (-2.7 + sw1 * 0.5, 0.45, -0.5), 0.14, 1.45, look["spot_a"], base_i * 0.78),
            ((0.0, 4.20, -1.6), (0.1 + sw2 * 0.4, 0.35, 0.8), 0.16, 1.65, look["spot_d"], base_i * 0.82),
            ((4.7, 3.95, 0.4), (2.8 - sw1 * 0.5, 0.45, -0.4), 0.14, 1.45, look["spot_b"], base_i * 0.78),
        )
    elif style == "jazz":
        beams = (
            ((-3.4, 4.30, -1.8), (-3.1 + sw1 * 0.3, 0.55, -0.5), 0.16, 1.45, look["spot_a"], base_i * 0.95),
            ((-0.8, 4.30, -2.1), (-0.7 + sw2 * 0.3, 0.85, -1.3), 0.18, 1.55, look["spot_d"], base_i * 0.90),
            ((0.3, 4.45, 0.6), (0.15 + sw1 * 0.25, 0.35, 1.05), 0.16, 1.40, look["spot_b"], base_i * 0.85),
            ((3.3, 4.30, -1.8), (3.1 - sw2 * 0.3, 0.55, -0.4), 0.16, 1.45, look["spot_c"], base_i * 0.92),
        )
    else:
        beams = (
            ((-4.0, 4.45, -2.2), (-2.4 + sw1 * 1.1, 0.35, 0.4), 0.16, 1.75, look["spot_a"], base_i * 1.10),
            ((-1.2, 4.45, -2.3), (-0.4 + sw2 * 0.9, 0.55, -0.8), 0.18, 1.65, look["spot_c"], base_i * 1.02),
            ((1.4, 4.45, -2.3), (0.9 - sw1 * 0.9, 0.55, -0.4), 0.18, 1.65, look["spot_b"], base_i * 1.06),
            ((4.0, 4.45, -2.2), (2.7 - sw2 * 1.1, 0.35, 0.2), 0.16, 1.75, look["spot_d"], base_i * 1.02),
        )

    for o, tgt, r0, r1, col, inten in beams:
        draw_volumetric_beam_3d(
            fb, cam, o, tgt, r_start=r0, r_end=r1,
            color=col, intensity=inten, mat_id=MAT_GLOW, depth_fade=True,
        )


def draw_floating_music_notes(
    fb: FrameBuffer3D,
    cam: Camera3D,
    note_pos: np.ndarray,
    note_col: np.ndarray,
    note_alpha: np.ndarray,
) -> None:
    """Render crisp colorful 3D glowing eighth-note silhouettes (head + stem + flag!)."""
    active = note_alpha > F32(0.06)
    if not active.any():
        return
    idx = np.flatnonzero(active)
    pts = note_pos[idx]
    cols = note_col[idx] * note_alpha[idx, None]

    sx, sy, sd, ok = cam.project(pts)
    if not ok.any():
        return
    vi = np.flatnonzero(ok)
    p_v, c_v = pts[vi], cols[vi]
    st = fb.get_stamper()

    # Crisp saturated note heads (smaller radius prevents bloom white-out!)
    rad = np.clip(cam.pixel_radius(F32(0.056), sd[vi]), F32(0.75), F32(1.85))
    st.soft_splat(fb, sx[vi], sy[vi], sd[vi], rad, c_v * F32(0.95), additive=True, mat_id=MAT_GLOW, depth_test=True)

    cam_r, cam_u = cam.right, cam.up
    stem_top = p_v + cam_r[None, :] * F32(0.048) + cam_u[None, :] * F32(0.22)
    stem_bot = p_v + cam_r[None, :] * F32(0.048)
    flag_tip = stem_top + cam_r[None, :] * F32(0.105) - cam_u[None, :] * F32(0.080)

    draw_line_3d(
        fb, cam,
        np.concatenate((stem_bot, stem_top), axis=0),
        np.concatenate((stem_top, flag_tip), axis=0),
        np.concatenate((c_v, c_v), axis=0),
        width_px=1.05, mat_id=MAT_GLOW, additive=True, glow=0.28,
    )
