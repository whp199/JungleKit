# SPDX-License-Identifier: AGPL-3.0-or-later
"""Landed Space Ark & procedural campsite activity props for Moonlit Campfire.

Keeps `campfire.py` clean and modular while providing:
  - `LandedArk`: pre-transformed monumental StasisKit Space Ark (adapted from
    `ark_mesh.build_ark_mesh`) resting on 4 extended hydraulic landing struts
    along the far moonlit shore/plateau, with pulsing emerald-gold Hydroponics
    Dome, warm stasis-bay window strips, portholes, blinking navigation beacons,
    and warm landing-pad glow.
  - `draw_craft_station`: cozy rustic craft workbench with glowing brass lamp,
    mini glowing lantern project, craft tools, golden tinkering sparks, and
    swaying handmade paper lanterns hung in nearby branches.
  - `draw_tea_corner`: moonlit tea mat, low rustic tea table, glazed ceramic
    teapot with rising white steam wisps, and porcelain teacups.
  - `draw_teacup_in_hand`, `draw_sparkler_in_hand`, and `draw_swim_ripples`:
    expressive hand-held props & concentric silver moonlit swimming ripples +
    splashing water droplets!
"""

from __future__ import annotations

import math
import numpy as np

from .ark_mesh import ark_rotation_matrix, build_ark_mesh, transform_points
from ._gfx3d import (
    F32,
    I32,
    MAT_CHAR,
    MAT_FLAME,
    MAT_GLOW,
    MAT_METAL,
    MAT_TERRAIN,
    MAT_WATER,
    MAT_WOOD,
    Camera3D,
    FrameBuffer3D,
    draw_capsule_3d,
    draw_ellipsoid_3d,
    draw_line_3d,
    rasterize_triangles,
    v3,
)


def _rot_y(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], F32)


def _box_mesh(
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    yaw: float,
    face_colors: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hx, hy, hz = half_extents
    vl = np.array(
        [
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        ],
        F32,
    )
    R = _rot_y(yaw)
    verts = (vl @ R.T) + v3(center)
    tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [5, 4, 7], [5, 7, 6],
            [4, 0, 3], [4, 3, 7],
            [1, 5, 6], [1, 6, 2],
            [3, 2, 6], [3, 6, 7],
            [4, 5, 1], [4, 1, 0],
        ],
        I32,
    )
    cols = np.repeat(np.asarray(face_colors, F32), 2, axis=0)
    return verts, tris, cols


def _prism_strut_mesh(
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    col: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp 4-sided tapered hydraulic strut prism (8 tris) for single-call batching."""
    d = p1 - p0
    ln = float(np.linalg.norm(d))
    if ln < 1e-4:
        d = v3(0.0, -1.0, 0.0)
    else:
        d = d / F32(ln)
    ref = v3(1.0, 0.0, 0.0) if abs(float(d[0])) < 0.8 else v3(0.0, 0.0, 1.0)
    u = np.cross(d, ref)
    u = u / F32(max(float(np.linalg.norm(u)), 1e-5))
    w = np.cross(d, u)
    offs = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    verts = []
    for ox, oz in offs:
        verts.append(p0 + (u * F32(ox) + w * F32(oz)) * F32(r0))
    for ox, oz in offs:
        verts.append(p1 + (u * F32(ox) + w * F32(oz)) * F32(r1))
    verts_a = np.asarray(verts, F32)
    tris = []
    nrms = []
    for j in range(4):
        jn = (j + 1) % 4
        # Side quad (j, jn, 4+jn, 4+j)
        tris.append((j, jn, 4 + jn))
        tris.append((j, 4 + jn, 4 + j))
        ox = offs[j][0] + offs[jn][0]
        oz = offs[j][1] + offs[jn][1]
        n = u * F32(ox) + w * F32(oz)
        nl = max(float(np.linalg.norm(n)), 1e-5)
        n = n / F32(nl)
        nrms.append(n)
        nrms.append(n)
    tris_a = np.asarray(tris, I32)
    nrms_a = np.asarray(nrms, F32)
    cols_a = np.broadcast_to(col.reshape(1, 3), (len(tris), 3)).copy()
    return verts_a, tris_a, cols_a, nrms_a


# -----------------------------------------------------------------------------
# Landed StasisKit Space Ark (pre-transformed once per variant -> <0.8 ms/frame!)
# -----------------------------------------------------------------------------
class LandedArk:
    """Monumental landed StasisKit Space Ark resting on extended landing struts."""

    def __init__(
        self,
        mesh,
        pos: tuple[float, float, float],
        yaw: float,
        scale: float = 0.28,
        pitch: float = 0.02,
        roll: float = 0.0,
    ):
        self.pos = v3(pos)
        self.scale = float(scale)
        rot = ark_rotation_matrix(yaw, pitch, roll)

        hull_v = transform_points(mesh.verts, self.pos, rot, scale)
        hull_n = (mesh.normals @ rot.T).astype(F32)

        # Calm standby emissive profile (glowing emerald-gold dome & warm stasis windows,
        # soft idle engine vents since the Ark has safely landed!)
        base_em = np.zeros_like(mesh.colors)
        dm = mesh.dome_mask
        wm = mesh.window_mask
        em = mesh.engine_mask
        base_em[dm] = mesh.colors[dm] * F32(0.88)
        base_em[wm] = mesh.colors[wm] * F32(0.95)
        base_em[em] = mesh.colors[em] * F32(0.28)
        hull_m = ~(dm | wm | em)
        base_em[hull_m] = mesh.colors[hull_m] * F32(0.08)

        # 4 sturdy extended hydraulic landing struts baked directly into the Ark mesh (1 draw call!)
        strut_roots_l = np.array(
            [
                [-4.6, -2.5,  8.5],
                [ 4.6, -2.5,  8.5],
                [-5.2, -2.6, -10.5],
                [ 5.2, -2.6, -10.5],
            ],
            F32,
        )
        strut_feet_l = np.array(
            [
                [-6.8, -6.8,  9.5],
                [ 6.8, -6.8,  9.5],
                [-7.5, -6.8, -11.5],
                [ 7.5, -6.8, -11.5],
            ],
            F32,
        )
        roots_w = transform_points(strut_roots_l, self.pos, rot, scale)
        feet_w = transform_points(strut_feet_l, self.pos, rot, scale)
        feet_w[:, 1] = F32(0.0)
        strut_col = np.array([0.34, 0.40, 0.50], F32)

        v_list = [hull_v]
        t_list = [mesh.tris]
        c_list = [mesh.colors]
        n_list = [hull_n]
        m_list = [mesh.mat_ids]
        e_list = [base_em.astype(F32)]
        dm_list = [dm]
        v_off = len(hull_v)
        for p0, p1 in zip(roots_w, feet_w):
            sv, st_i, sc, sn = _prism_strut_mesh(
                p0, p1, 0.22 * self.scale * 4.2, 0.30 * self.scale * 4.2, strut_col
            )
            v_list.append(sv)
            t_list.append(st_i + I32(v_off))
            c_list.append(sc)
            n_list.append(sn)
            m_list.append(np.full(len(st_i), MAT_METAL, dtype=mesh.mat_ids.dtype))
            e_list.append(np.broadcast_to((strut_col * F32(0.10)).reshape(1, 3), (len(st_i), 3)).copy())
            dm_list.append(np.zeros(len(st_i), dtype=bool))
            v_off += len(sv)

        self.verts = np.concatenate(v_list, axis=0).astype(F32)
        self.tris = np.concatenate(t_list, axis=0).astype(I32)
        self.colors = np.concatenate(c_list, axis=0).astype(F32)
        self.normals = np.concatenate(n_list, axis=0).astype(F32)
        self.mat_ids = np.concatenate(m_list, axis=0)
        self.base_em = np.concatenate(e_list, axis=0).astype(F32)
        self._em_buf = self.base_em.copy()
        self.dome_mask = np.concatenate(dm_list, axis=0)
        self._dome_base = self.base_em[self.dome_mask].copy()

        # World-space flank portholes
        ph_local = mesh.portholes[::2, :3]
        self.ph_pos = transform_points(ph_local, self.pos, rot, scale)
        self.ph_rad = (mesh.portholes[::2, 3] * F32(scale)).astype(F32)
        self.ph_col = mesh.porthole_cols[::2].astype(F32)

        # World-space navigation beacons + Hydroponics Dome & belly pad anchors
        self.beacon_pos = np.asarray(
            [transform_points(np.array([[bx, by, bz]], F32), self.pos, rot, scale)[0] for bx, by, bz, _, _ in mesh.beacons],
            F32,
        )
        self.beacon_col = np.asarray([v3(bcol) for _, _, _, bcol, _ in mesh.beacons], F32)
        self.beacon_ph = np.asarray([float(bph) * 6.283 for _, _, _, _, bph in mesh.beacons], F32)

        self.dome_center = transform_points(np.array([[0.0, 4.8, 1.5]], F32), self.pos, rot, scale)[0]
        self.belly_pad = v3(float(self.pos[0]), 0.12, float(self.pos[2]))
        self._aura_pts = np.stack((self.dome_center, self.belly_pad), axis=0).astype(F32)
        self._aura_r = np.array([2.25, 2.40], F32)

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        t: float,
        pad_env: float,
        moon_vis: float = 1.0,
    ) -> None:
        mdir = look["moon_dir"]
        lcol = look["moon_light"] * F32(1.45 * moon_vis)
        asky = look["amb_sky"] * F32(1.55)
        agnd = look["amb_gnd"] * F32(1.10)
        fcol = look["fog_col"]

        # 1. Full StasisKit Space Ark armored hull + Hydroponics Dome + Baked Landing Struts (1 call!)
        dome_pulse = F32(0.88 + 0.14 * math.sin(t * 1.1) + 0.22 * pad_env)
        self._em_buf[self.dome_mask] = self._dome_base * dome_pulse
        rasterize_triangles(
            fb,
            cam,
            self.verts,
            self.tris,
            self.colors,
            normals=self.normals,
            mat_ids=self.mat_ids,
            light_dir=mdir,
            light_col=lcol,
            amb_sky=asky,
            amb_gnd=agnd,
            fog_col=fcol,
            fog_dist=92.0,
            cull_back=True,
            emissive=self._em_buf,
            spec_strength=0.28,
            spec_power=26.0,
        )

        # 2. Batched flank portholes, Hydroponics Dome + belly pad aura & blinking beacons
        st = fb.get_stamper()
        psx, psy, pdep, pok = cam.project(self.ph_pos)
        if pok.any():
            pi = np.flatnonzero(pok)
            st.soft_splat(
                fb,
                psx[pi],
                psy[pi],
                pdep[pi] - F32(0.25),
                np.clip(cam.pixel_radius(self.ph_rad[pi] * F32(1.4), pdep[pi]), F32(0.45), F32(1.10)),
                self.ph_col[pi] * F32(0.68),
                additive=True,
                mat_id=MAT_GLOW,
                depth_test=True,
            )

        asx, asy, adep, aok = cam.project(self._aura_pts)
        if aok.any():
            ai = np.flatnonzero(aok)
            acols = np.stack(
                (
                    np.array([0.24, 0.86, 0.56], F32) * F32(0.28 * float(dome_pulse)),
                    np.array([0.95, 0.68, 0.28], F32) * F32(0.20),
                ),
                axis=0,
            )
            st.soft_splat(
                fb,
                asx[ai],
                asy[ai],
                adep[ai] - F32(0.2),
                np.clip(cam.pixel_radius(self._aura_r[ai], adep[ai]), F32(2.0), F32(6.5)),
                acols[ai],
                additive=True,
                mat_id=None,
                depth_test=True,
            )

        if len(self.beacon_pos):
            blink = F32(0.22) + F32(0.78) * np.power(np.maximum(F32(0.0), np.sin(F32(t * 2.4) + self.beacon_ph)), F32(4.0))
            ksx, ksy, kdep, kok = cam.project(self.beacon_pos)
            if kok.any():
                ki = np.flatnonzero(kok)
                st.soft_splat(
                    fb,
                    ksx[ki],
                    ksy[ki],
                    kdep[ki] - F32(0.30),
                    np.clip(cam.pixel_radius(0.32, kdep[ki]), F32(0.75), F32(1.9)),
                    self.beacon_col[ki] * (blink[ki] * F32(0.95))[:, None],
                    additive=True,
                    mat_id=MAT_GLOW,
                    depth_test=True,
                )


def build_landed_arks() -> dict[str, LandedArk]:
    """Build one pre-transformed LandedArk per variant (shared source mesh, <40 KB RAM)."""
    src = build_ark_mesh()
    return {
        # Moon is upper-right -> Landed Ark sits grandly on the far north-west peninsula!
        "lakeside": LandedArk(src, pos=(-5.8, 1.90, -24.5), yaw=1.08, scale=0.28, pitch=0.015),
        # Moon is upper-left -> Landed Ark perches on the far right alpine plateau!
        "pine_meadow": LandedArk(src, pos=(6.0, 2.02, -25.5), yaw=-1.10, scale=0.285, pitch=0.02),
        # Moon is upper-right -> Landed Ark rests on the distant coastal headland spit!
        "beach_bonfire": LandedArk(src, pos=(-6.2, 1.85, -26.2), yaw=1.04, scale=0.285, pitch=0.01),
    }


# -----------------------------------------------------------------------------
# Activity 1: Cozy Craft Workbench + Hanging Handmade Paper Lanterns
# -----------------------------------------------------------------------------
class CraftStation:
    """Cozy rustic craft bench with work-lamp, glowing project, and hanging paper lanterns."""

    def __init__(self, center=(-3.16, 0.0, 0.14), yaw=0.45):
        self.center = v3(center)
        self.yaw = float(yaw)
        self.R = _rot_y(self.yaw)
        wood_top = np.array([0.46, 0.31, 0.18], F32)
        wood_side = np.array([0.32, 0.21, 0.12], F32)
        wood_dark = np.array([0.22, 0.14, 0.09], F32)
        # Bake tabletop + 4 wooden legs into a single fast static mesh (1 draw call!)
        tv, tt, tc = _box_mesh(
            (center[0], 0.56, center[2]),
            (0.46, 0.045, 0.26),
            yaw,
            [wood_side, wood_dark, wood_side, wood_side, wood_top, wood_dark],
        )
        v_list, t_list, c_list = [tv], [tt], [tc]
        v_off = len(tv)
        leg_cols = [wood_dark] * 6
        for lx in (-0.36, 0.36):
            for lz in (-0.18, 0.18):
                lc = self.center + self.R @ v3(lx, 0.27, lz)
                lv, lt, lcol = _box_mesh(tuple(lc), (0.042, 0.27, 0.042), yaw, leg_cols)
                v_list.append(lv)
                t_list.append(lt + I32(v_off))
                c_list.append(lcol)
                v_off += len(lv)
        self.bench_mesh = (
            np.concatenate(v_list, axis=0).astype(F32),
            np.concatenate(t_list, axis=0).astype(I32),
            np.concatenate(c_list, axis=0).astype(F32),
        )
        self.lamp_pos = self.center + self.R @ v3(-0.30, 0.72, -0.06)
        self.proj_pos = self.center + self.R @ v3(0.08, 0.70, 0.04)

        # Hanging finished handmade paper lanterns cleanly framed inside nearby boughs
        self.lantern_anchors = [
            (v3(-3.15, 2.55, -1.65), np.array([1.00, 0.72, 0.32], F32)),   # warm amber
            (v3(-3.55, 2.68, -0.55), np.array([0.38, 0.98, 0.82], F32)),   # celadon-jade
            (v3( 3.22, 2.52, -1.55), np.array([1.00, 0.60, 0.70], F32)),   # blossom rose
            (v3( 2.68, 2.74, -2.35), np.array([1.00, 0.88, 0.46], F32)),   # honey gold
        ]

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        fire_only: list,
        t: float,
        active: bool,
        craft_count: int,
        wind_x: float,
    ) -> None:
        mdir = look["moon_dir"]
        lcol = look["moon_light"]
        asky = look["amb_sky"]
        agnd = look["amb_gnd"]

        # Merged craft workbench (tabletop + 4 legs in 1 single rasterize_triangles call!)
        tv, tt, tc = self.bench_mesh
        rasterize_triangles(
            fb, cam, tv, tt, tc, mat_ids=MAT_WOOD, light_dir=mdir, light_col=lcol,
            amb_sky=asky, amb_gnd=agnd, point_lights=fire_only, spec_strength=0.05,
        )

        # Warm brass craft lamp & vivid glowing handmade lantern project on bench
        draw_ellipsoid_3d(
            fb, cam, self.lamp_pos, (0.068, 0.095, 0.068),
            np.array([1.00, 0.82, 0.38], F32), mat_id=MAT_GLOW,
            light_dir=mdir, emissive=0.95 if active else 0.55,
        )
        pcol = np.array([0.32, 0.98, 0.86], F32) if (craft_count % 2 == 0) else np.array([1.00, 0.64, 0.76], F32)
        draw_ellipsoid_3d(
            fb, cam, self.proj_pos, (0.115, 0.105, 0.115), pcol,
            mat_id=MAT_GLOW, light_dir=mdir, point_lights=fire_only,
            emissive=0.92 if active else 0.35,
        )

        # Batched hanging handmade paper lanterns (1 draw_line_3d for cords + 1 batched soft_splat!)
        st = fb.get_stamper()
        n_show = min(len(self.lantern_anchors), max(2, craft_count))
        c_top = np.empty((n_show, 3), F32)
        c_bot = np.empty((n_show, 3), F32)
        l_col = np.empty((n_show, 3), F32)
        for li in range(n_show):
            anc, col = self.lantern_anchors[li]
            sw = 0.08 * math.sin(t * 1.8 + li * 1.5) + 0.10 * wind_x
            c_top[li] = anc + v3(0.0, 0.44, 0.0)
            c_bot[li] = anc + v3(sw, 0.0, sw * 0.35)
            l_col[li] = col
        draw_line_3d(fb, cam, c_top, c_bot, v3(0.14, 0.14, 0.16), width_px=0.8, mat_id=MAT_WOOD, alpha=0.65)

        # Combine lantern glowing cores + halos + bench lamp glow into batched splats!
        glow_pts = np.concatenate((c_bot, self.lamp_pos[None, :], self.proj_pos[None, :]), axis=0)
        glow_cols = np.concatenate(
            (
                l_col,
                (np.array([1.00, 0.72, 0.24], F32) * F32(0.85 if active else 0.45))[None, :],
                (pcol * F32(1.05 if active else 0.40))[None, :],
            ),
            axis=0,
        )
        glow_r = np.array([0.13] * n_show + [0.22, 0.26 if active else 0.14], F32)
        gx, gy, gd, gok = cam.project(glow_pts)
        if gok.any():
            gi = np.flatnonzero(gok)
            st.soft_splat(
                fb, gx[gi], gy[gi], gd[gi] - F32(0.05),
                np.clip(cam.pixel_radius(glow_r[gi] * F32(2.2), gd[gi]), F32(1.4), F32(3.8)),
                glow_cols[gi] * F32(0.36), additive=True, mat_id=MAT_GLOW, depth_test=True,
            )
            st.soft_splat(
                fb, gx[gi], gy[gi], gd[gi] - F32(0.09),
                np.clip(cam.pixel_radius(glow_r[gi] * F32(0.95), gd[gi]), F32(0.85), F32(2.1)),
                glow_cols[gi] * F32(0.95), additive=False, mat_id=MAT_GLOW, depth_test=True,
            )

        # Vivid turquoise-gold tinkering craft sparks popping clearly above the workbench!
        if active:
            n_sp = 9
            s_pts = np.empty((n_sp, 3), F32)
            s_col = np.empty((n_sp, 3), F32)
            for i in range(n_sp):
                u = (t * 2.1 + i / n_sp) % 1.0
                ang = i * 2.3 + t * 1.6
                s_pts[i] = self.proj_pos + v3(
                    math.cos(ang) * 0.28 * u,
                    0.08 + 0.48 * u - 0.26 * u * u,
                    math.sin(ang) * 0.22 * u,
                )
                fade = math.sin(math.pi * u)
                sc_base = np.array([0.45, 1.00, 0.90], F32) if (i % 2 == 0) else np.array([1.00, 0.92, 0.42], F32)
                s_col[i] = sc_base * F32(1.35 * fade)
            sx, sy, sd, ok = cam.project(s_pts)
            if ok.any():
                vi = np.flatnonzero(ok)
                st.soft_splat(
                    fb, sx[vi], sy[vi], sd[vi] - F32(0.06),
                    np.clip(cam.pixel_radius(0.072, sd[vi]), F32(0.75), F32(1.7)),
                    s_col[vi], additive=True, mat_id=MAT_GLOW, depth_test=True,
                )


# -----------------------------------------------------------------------------
# Activity 2: Moonlit Tea Corner (Steaming Ceramic Teapot & Porcelain Teacups)
# -----------------------------------------------------------------------------
class TeaCorner:
    """Cozy moonlit tea stump with steaming celadon teapot & glowing tea-warmer."""

    def __init__(self, center=(2.74, 0.0, 0.24)):
        self.center = v3(center)
        self.top = self.center + v3(0.0, 0.36, 0.0)
        self.pot_pos = self.top + v3(-0.02, 0.12, 0.0)

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        fire_only: list,
        t: float,
        active: bool,
        wind_x: float,
    ) -> None:
        mdir = look["moon_dir"]
        lcol = look["moon_light"]
        asky = look["amb_sky"]
        agnd = look["amb_gnd"]

        # Low rustic wooden tea stump + tray top
        draw_capsule_3d(
            fb, cam, self.center, self.top, 0.25, np.array([0.26, 0.16, 0.10], F32),
            r1=0.25, mat_id=MAT_WOOD, light_dir=mdir, light_col=lcol,
            amb_sky=asky, amb_gnd=agnd, point_lights=fire_only, spec=0.0,
        )
        draw_ellipsoid_3d(
            fb, cam, self.top + v3(0.0, 0.015, 0.0), (0.30, 0.035, 0.27),
            np.array([0.52, 0.37, 0.22], F32), mat_id=MAT_WOOD,
            light_dir=mdir, light_col=lcol, amb_sky=asky, amb_gnd=agnd,
            point_lights=fire_only, spec=0.0,
        )

        # Glossy celadon-jade ceramic teapot with warm tea-warmer glow!
        pot_c = np.array([0.48, 0.90, 0.84], F32)
        draw_ellipsoid_3d(
            fb, cam, self.pot_pos, (0.135, 0.105, 0.135), pot_c,
            mat_id=MAT_CHAR, light_dir=mdir, light_col=lcol,
            amb_sky=asky, amb_gnd=agnd, point_lights=fire_only, spec=0.55,
            emissive=0.34 if active else 0.14,
        )
        draw_ellipsoid_3d(
            fb, cam, self.pot_pos + v3(0.0, 0.11, 0.0), 0.036, np.array([0.98, 0.88, 0.56], F32),
            mat_id=MAT_GLOW, light_dir=mdir, point_lights=fire_only, emissive=0.30,
        )

        # Delicate rising white steam wisps + warm tea-warmer candle aura!
        st = fb.get_stamper()
        n_st = 6 if active else 3
        s_pts = np.empty((n_st + 1, 3), F32)
        s_rad = np.empty(n_st + 1, F32)
        s_col = np.empty((n_st + 1, 3), F32)
        for i in range(n_st):
            u = (t * 0.55 + i / n_st) % 1.0
            s_pts[i] = self.pot_pos + v3(
                0.045 * math.sin(t * 2.4 + u * 6.0) + 0.10 * wind_x * u,
                0.13 + 0.54 * u,
                0.03 * math.cos(t * 2.0 + u * 5.0),
            )
            s_rad[i] = 0.055 + 0.065 * u
            env = math.sin(math.pi * u) * (0.48 if active else 0.26)
            s_col[i] = np.array([0.96, 0.98, 1.00], F32) * F32(env)
        s_pts[n_st] = self.pot_pos + v3(0.0, -0.04, 0.05)
        s_rad[n_st] = 0.28
        s_col[n_st] = np.array([1.00, 0.72, 0.30], F32) * F32(0.32 if active else 0.14)
        sx, sy, sd, ok = cam.project(s_pts)
        if ok.any():
            vi = np.flatnonzero(ok)
            st.soft_splat(
                fb, sx[vi], sy[vi], sd[vi] - F32(0.05),
                np.clip(cam.pixel_radius(s_rad[vi], sd[vi]), F32(0.85), F32(2.8)),
                s_col[vi], additive=True, mat_id=None, depth_test=True,
            )


def draw_teacup_in_hand(
    fb: FrameBuffer3D,
    cam: Camera3D,
    hand_pos: np.ndarray,
    mdir: np.ndarray,
    char_lights: list,
    t: float,
    cup_col=(0.98, 0.95, 0.88),
) -> None:
    """Porcelain teacup held warmly in hand with bright curling steam wisp."""
    cp = hand_pos + v3(0.0, 0.045, 0.03)
    draw_ellipsoid_3d(
        fb, cam, cp, (0.072, 0.060, 0.072), v3(cup_col),
        mat_id=MAT_GLOW, light_dir=mdir, point_lights=char_lights,
        emissive=np.array([0.36, 0.32, 0.24], F32), spec=0.45,
    )
    # 2 curling white steam puffs rising above the warm porcelain teacup!
    s_pts = np.empty((2, 3), F32)
    s_col = np.empty((2, 3), F32)
    s_rad = np.empty(2, F32)
    for k in range(2):
        u = (t * 0.75 + k * 0.5) % 1.0
        s_pts[k] = cp + v3(0.035 * math.sin(t * 3.0 + k * 2.2), 0.08 + 0.24 * u, 0.02)
        s_rad[k] = 0.052 + 0.040 * u
        s_col[k] = np.array([0.96, 0.98, 1.00], F32) * F32(0.55 * math.sin(math.pi * u))
    sx, sy, sd, ok = cam.project(s_pts)
    if ok.any():
        vi = np.flatnonzero(ok)
        fb.get_stamper().soft_splat(
            fb, sx[vi], sy[vi], sd[vi] - F32(0.05),
            np.clip(cam.pixel_radius(s_rad[vi], sd[vi]), F32(0.80), F32(2.2)),
            s_col[vi], additive=True, mat_id=None, depth_test=True,
        )


def draw_sparkler_in_hand(
    fb: FrameBuffer3D,
    cam: Camera3D,
    hand_pos: np.ndarray,
    R: np.ndarray,
    scale: float,
    t: float,
    side: int = -1,
) -> None:
    """Fizzing summer golden hand-held sparkler with blazing star core & flying micro-sparks!"""
    tip = hand_pos + F32(scale) * (R @ v3(side * 0.12, 0.30, 0.12))
    draw_line_3d(fb, cam, hand_pos, tip, v3(0.55, 0.48, 0.42), width_px=0.9, mat_id=MAT_WOOD)
    st = fb.get_stamper()
    sx, sy, sd, ok = cam.project(tip)
    if bool(ok):
        flk = 0.85 + 0.25 * math.sin(t * 28.0)
        st.soft_splat(
            fb, sx, sy, sd - F32(0.05),
            np.clip(cam.pixel_radius(0.24, sd), F32(1.4), F32(4.2)),
            np.array([1.00, 0.72, 0.24], F32) * F32(0.58 * flk),
            additive=True, mat_id=MAT_GLOW, depth_test=True,
        )
        st.soft_splat(
            fb, sx, sy, sd - F32(0.08),
            np.clip(cam.pixel_radius(0.09, sd), F32(0.75), F32(1.9)),
            np.array([1.00, 0.98, 0.86], F32) * F32(1.25 * flk),
            additive=True, mat_id=MAT_GLOW, depth_test=True,
        )
    # 7 tiny fizzing golden spark rays popping outward in 3D from the sparkler tip!
    n_f = 7
    f_pts = np.empty((n_f, 3), F32)
    f_col = np.empty((n_f, 3), F32)
    for i in range(n_f):
        u = (t * 4.2 + i * 0.37) % 1.0
        a1 = i * 2.399 + t * 5.0
        a2 = math.sin(i * 1.7 + t * 3.0)
        rad = 0.06 + 0.26 * u
        f_pts[i] = tip + v3(
            math.cos(a1) * math.cos(a2) * rad,
            math.sin(a2) * rad - 0.12 * u * u,
            math.sin(a1) * math.cos(a2) * rad,
        )
        f_col[i] = np.array([1.00, 0.86, 0.36], F32) * F32(1.15 * (1.0 - u))
    fx, fy, fd, fok = cam.project(f_pts)
    if fok.any():
        vi = np.flatnonzero(fok)
        st.soft_splat(
            fb, fx[vi], fy[vi], fd[vi] - F32(0.06),
            np.clip(cam.pixel_radius(0.045, fd[vi]), F32(0.50), F32(1.15)),
            f_col[vi], additive=True, mat_id=MAT_GLOW, depth_test=True,
        )


# -----------------------------------------------------------------------------
# Activity 5: Concentric Glowing Silver Moonlit Swimming Ripples & Water Splashes
# -----------------------------------------------------------------------------
def draw_swim_ripples(
    fb: FrameBuffer3D,
    cam: Camera3D,
    swim_x: float,
    swim_z: float,
    t: float,
    moon_col: np.ndarray,
    fire_col: np.ndarray,
) -> None:
    """Expanding concentric aqua-silver water ripple rings + splashing droplets around swimmer!"""
    n_seg = 16
    angs = np.linspace(0.0, 2.0 * math.pi, n_seg + 1, dtype=F32)
    ca = np.cos(angs)
    sa = np.sin(angs)
    ring_col_base = moon_col * F32(0.45) + np.array([0.42, 0.84, 1.00], F32) * F32(0.55)

    p0_list, p1_list, c_list = [], [], []
    for r_i in range(3):
        u = (t * 0.62 + r_i / 3.0) % 1.0
        rad = 0.40 + 1.18 * u
        fade = math.sin(math.pi * u) * (1.0 - 0.35 * u)
        pts = np.stack(
            [
                F32(swim_x) + ca * F32(rad),
                np.full(n_seg + 1, F32(0.04), F32),
                F32(swim_z) + sa * F32(rad * 0.84),
            ],
            axis=1,
        )
        col = ring_col_base * F32(0.46 * fade) + fire_col * F32(0.06 * fade)
        p0_list.append(pts[:-1])
        p1_list.append(pts[1:])
        c_list.append(np.broadcast_to(col.reshape(1, 3), (n_seg, 3)))
    draw_line_3d(
        fb, cam,
        np.concatenate(p0_list, axis=0),
        np.concatenate(p1_list, axis=0),
        np.concatenate(c_list, axis=0),
        width_px=0.85, mat_id=MAT_WATER, additive=True, alpha=0.58,
    )

    # Sparkling silver water splash droplets arcing upward around her paddling arms!
    n_dr = 8
    d_pts = np.empty((n_dr, 3), F32)
    d_col = np.empty((n_dr, 3), F32)
    for i in range(n_dr):
        u = (t * 2.4 + i / n_dr) % 1.0
        side = -1.0 if i % 2 == 0 else 1.0
        ang = (i * 1.15) + t * 1.6
        r_out = 0.28 + 0.44 * u
        d_pts[i] = v3(
            swim_x + side * (0.24 + 0.36 * u) + 0.14 * math.cos(ang),
            0.08 + 0.60 * u - 0.54 * u * u,
            swim_z + 0.18 * math.sin(ang) * r_out,
        )
        d_col[i] = np.array([0.74, 0.94, 1.00], F32) * F32(0.88 * math.sin(math.pi * u))
    sx, sy, sd, ok = cam.project(d_pts)
    if ok.any():
        vi = np.flatnonzero(ok)
        fb.get_stamper().soft_splat(
            fb, sx[vi], sy[vi], sd[vi] - F32(0.08),
            np.clip(cam.pixel_radius(0.062, sd[vi]), F32(0.60), F32(1.35)),
            d_col[vi], additive=True, mat_id=MAT_GLOW, depth_test=True,
        )
