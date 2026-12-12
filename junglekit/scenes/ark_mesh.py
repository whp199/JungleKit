# SPDX-License-Identifier: AGPL-3.0-or-later
"""3D Space Ark mesh builder for Space Ark Descent (StasisKit generation vessel).

Builds a crisp, architectural multi-part 3D mesh of the colossal StasisKit Space Ark:
  * Elongated sculpted interstellar generation hull with beveled armor chines & bronze ribs
  * Sleek horizontal golden Forward Viewport command bridge (StasisKit Scene 1 homage)
  * Iconic illuminated ribbed-glass Hydroponics Dome / Biosphere Vault glowing emerald-gold
  * Swept architectural habitat wings & outboard hover-descent engine nacelles
  * Tiered aft command tower & dorsal comms keel (low, majestic capital-ship profile!)
  * Recessed quad stern drive bells & ventral landing-site scanner emitter ring

Local coordinate frame (metres):
  +X starboard (right), +Y dorsal (up), +Z prow (forward), -Z stern (engines).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Material IDs aligned with junglekit.scenes._gfx3d
MAT_METAL = 5
MAT_GLOW = 9
MAT_FLAME = 10


@dataclass
class ArkMesh:
    """Static local-space Space Ark mesh and attachment anchors."""

    verts: np.ndarray            # (Nv, 3) float32
    tris: np.ndarray             # (Nt, 3) int32
    colors: np.ndarray           # (Nt, 3) float32
    normals: np.ndarray          # (Nt, 3) float32 outward unit normals
    mat_ids: np.ndarray          # (Nt,) uint8
    emissive: np.ndarray         # (Nt,) float32 0..1
    dome_mask: np.ndarray        # (Nt,) bool
    window_mask: np.ndarray      # (Nt,) bool
    engine_mask: np.ndarray      # (Nt,) bool
    rear_thrusters: np.ndarray   # (6, 4) float32 (x, y, z, radius)
    hover_thrusters: np.ndarray  # (4, 4) float32 (x, y, z, radius)
    scanner_origin: np.ndarray   # (3,) float32
    beacons: tuple[tuple[float, float, float, tuple[float, float, float], float], ...]
    portholes: np.ndarray        # (Np, 4) float32 (x, y, z, radius)
    porthole_cols: np.ndarray    # (Np, 3) float32
    beacon_pts: np.ndarray       # (Nb, 3) float32 precomputed for batched splat
    beacon_cols: np.ndarray      # (Nb, 3) float32
    beacon_phases: np.ndarray    # (Nb,) float32
    dome_core_mask: np.ndarray   # (Nt,) bool warm botanical inner crest panes
    conduit_mask: np.ndarray     # (Nt,) bool subtle pulsing hull energy trim


class _MeshBuilder:
    """Accumulates triangles with guaranteed outward winding."""

    def __init__(self):
        self.verts: list[tuple[float, float, float]] = []
        self.tris: list[tuple[int, int, int]] = []
        self.cols: list[tuple[float, float, float]] = []
        self.mats: list[int] = []
        self.emiss: list[float] = []
        self.tags: list[str] = []

    def add_vert(self, x: float, y: float, z: float) -> int:
        idx = len(self.verts)
        self.verts.append((float(x), float(y), float(z)))
        return idx

    def add_tri(self, a: int, b: int, c: int, col, mat=MAT_METAL, emissive=0.0, tag="hull",
                outward_hint=None):
        va = self.verts[a]
        vb = self.verts[b]
        vc = self.verts[c]
        ux, uy, uz = vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]
        vx, vy, vz = vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        if nx * nx + ny * ny + nz * nz < 1e-10:
            return
        if outward_hint is not None:
            if nx * outward_hint[0] + ny * outward_hint[1] + nz * outward_hint[2] < 0.0:
                b, c = c, b
        self.tris.append((a, b, c))
        self.cols.append((float(col[0]), float(col[1]), float(col[2])))
        self.mats.append(int(mat))
        self.emiss.append(float(emissive))
        self.tags.append(tag)

    def add_quad(self, a: int, b: int, c: int, d: int, col, mat=MAT_METAL, emissive=0.0,
                 tag="hull", outward_hint=None):
        self.add_tri(a, b, c, col, mat, emissive, tag, outward_hint)
        self.add_tri(a, c, d, col, mat, emissive, tag, outward_hint)

    def add_loft(self, rings: list[list[tuple[float, float, float]]],
                 face_style_fn, cap_start=None, cap_end=None):
        """Loft a closed tube through rings of equal length K with automatic outward hints."""
        ring_ids = [[self.add_vert(*p) for p in ring] for ring in rings]
        k = len(rings[0])
        for i in range(len(rings) - 1):
            r0, r1 = rings[i], rings[i + 1]
            id0, id1 = ring_ids[i], ring_ids[i + 1]
            cx = 0.5 * (sum(p[0] for p in r0) + sum(p[0] for p in r1)) / k
            cy = 0.5 * (sum(p[1] for p in r0) + sum(p[1] for p in r1)) / k
            cz = 0.5 * (sum(p[2] for p in r0) + sum(p[2] for p in r1)) / k
            for j in range(k):
                jn = (j + 1) % k
                mx = 0.25 * (r0[j][0] + r0[jn][0] + r1[j][0] + r1[jn][0])
                my = 0.25 * (r0[j][1] + r0[jn][1] + r1[j][1] + r1[jn][1])
                mz = 0.25 * (r0[j][2] + r0[jn][2] + r1[j][2] + r1[jn][2])
                hint = (mx - cx, my - cy, mz - cz)
                col, mat, em, tag = face_style_fn(i, j)
                self.add_quad(id0[j], id0[jn], id1[jn], id1[j], col, mat, em, tag, hint)

        if cap_start is not None:
            r0 = rings[0]
            cid = self.add_vert(sum(p[0] for p in r0) / k, sum(p[1] for p in r0) / k, sum(p[2] for p in r0) / k)
            col, mat, em, tag, hint = cap_start
            for j in range(k):
                self.add_tri(cid, ring_ids[0][j], ring_ids[0][(j + 1) % k], col, mat, em, tag, hint)

        if cap_end is not None:
            rn = rings[-1]
            cid = self.add_vert(sum(p[0] for p in rn) / k, sum(p[1] for p in rn) / k, sum(p[2] for p in rn) / k)
            col, mat, em, tag, hint = cap_end
            for j in range(k):
                self.add_tri(cid, ring_ids[-1][j], ring_ids[-1][(j + 1) % k], col, mat, em, tag, hint)


def _oct_ring(z: float, w_top: float, w_mid: float, w_bot: float,
              y_top: float, y_mid_hi: float, y_mid_lo: float, y_bot: float):
    """8-point symmetric armored hull cross-section ring at station z."""
    return [
        (-w_top, y_top, z),
        (w_top, y_top, z),
        (w_mid, y_mid_hi, z),
        (w_mid, y_mid_lo, z),
        (w_bot, y_bot, z),
        (-w_bot, y_bot, z),
        (-w_mid, y_mid_lo, z),
        (-w_mid, y_mid_hi, z),
    ]


def build_ark_mesh() -> ArkMesh:
    """Construct the colossal StasisKit Space Ark multi-part 3D triangle mesh."""
    mb = _MeshBuilder()

    # Sculpted pearlescent ceramic-titanium hull + warm bronze ribs + conservatory dome glass
    HULL_TOP = (0.84, 0.88, 0.94)      # Gleaming sunlit ceramic-titanium dorsal deck
    HULL_UPPER = (0.62, 0.70, 0.82)    # Crisp metallic upper beveled armor plates
    HULL_FLANK = (0.42, 0.51, 0.65)    # Sculpted steel-blue hull flanks (high facet contrast)
    HULL_LOWER = (0.31, 0.39, 0.52)    # Ventral lower hull bevels
    HULL_BELLY = (0.20, 0.27, 0.38)    # Armored dark-slate ventral keel
    HULL_TRIM = (0.94, 0.72, 0.36)     # Warm bronze-gold structural accent ribs
    CONDUIT_CYAN = (0.24, 0.88, 0.96)  # Subtle luminous cyan architectural trim strip
    PROW_GOLD = (1.00, 0.80, 0.34)     # Forward Viewport command bridge panoramic slit
    STASIS_WIN = (1.00, 0.74, 0.32)    # Warm golden flank viewport gallery strips
    DOME_GLASS_A = (0.12, 0.66, 0.44)  # Deep emerald-viridian conservatory side glass
    DOME_GLASS_B = (0.42, 0.84, 0.36)  # Sunlit lush botanical canopy mid-glass
    DOME_CORE = (0.86, 0.92, 0.42)     # Warm golden-emerald sunlit conservatory crown
    DOME_RIB = (0.18, 0.23, 0.32)      # Crisp dark vaulted steel structural ribs
    DOME_SILL = (0.82, 0.62, 0.32)     # Bronze conservatory base sill ring
    WING_TOP = (0.72, 0.79, 0.89)
    WING_BOT = (0.24, 0.32, 0.44)
    TOWER_WALL = (0.46, 0.55, 0.68)
    TOWER_DARK = (0.24, 0.31, 0.43)
    NOZZLE_DARK = (0.10, 0.13, 0.20)
    ENGINE_CORE = (0.28, 0.90, 1.00)
    SCAN_EMITTER = (0.26, 0.96, 0.98)

    # ------------------------------------------------------------------
    # 1. ELONGATED ARMORED GENERATION HULL (8 stations, z = -22.5 .. +25.0)
    # ------------------------------------------------------------------
    hull_stations = [
        # (z,     w_top, w_mid, w_bot, y_top, y_mhi, y_mlo, y_bot)
        (-22.5,   3.0,   4.6,   2.8,   2.1,   1.2,  -1.2,  -2.2),  # 0: stern drive bulkhead
        (-15.5,   4.4,   6.5,   3.9,   3.0,   1.7,  -1.5,  -2.9),  # 1: aft reactor & cathedral deck
        ( -7.5,   4.9,   7.1,   4.3,   3.4,   1.9,  -1.7,  -3.2),  # 2: aft hydroponics deck
        (  3.5,   4.8,   6.9,   4.2,   3.4,   1.9,  -1.7,  -3.2),  # 3: midship biosphere deck
        ( 12.5,   3.9,   5.7,   3.3,   3.0,   1.6,  -1.4,  -2.7),  # 4: forward bridge shoulder
        ( 16.0,   3.1,   4.6,   2.5,   2.4,   1.2,  -1.1,  -2.2),  # 5: Forward Viewport slit deck
        ( 20.5,   1.8,   2.9,   1.4,   1.5,   0.7,  -0.7,  -1.4),  # 6: prow armor taper
        ( 25.0,   0.45,  0.9,   0.35,  0.35,  0.05, -0.35, -0.7),  # 7: sweeping prow beak
    ]
    hull_rings = [_oct_ring(*st) for st in hull_stations]

    def _hull_style(seg: int, face: int):
        # Crisp Forward Viewport panoramic slit on seg 4 upper bevels (faces 1 & 7)
        if seg == 4 and face in (1, 7):
            return (PROW_GOLD, MAT_GLOW, 0.82, "window")
        # Warm bronze ceremonial trim bands on forward prow deck, prow ridge & aft bulkhead
        if (seg in (5, 6) and face == 0) or (seg == 0 and face == 0):
            return (HULL_TRIM, MAT_METAL, 0.08, "hull")
        # Illuminated midship flank viewing galleries along seg 2
        if seg == 2 and face in (2, 6):
            return (STASIS_WIN, MAT_GLOW, 0.50, "window")
        # Warm bronze architectural trim on midship shoulder; clean steel-blue prow flank
        if seg == 3 and face in (1, 7):
            return (HULL_TRIM, MAT_METAL, 0.06, "hull")
        if seg == 5 and face in (1, 7):
            return (HULL_TRIM, MAT_METAL, 0.08, "hull")
        if face == 0:
            return (HULL_TOP, MAT_METAL, 0.0, "hull")
        if face in (1, 7):
            return (HULL_UPPER, MAT_METAL, 0.0, "hull")
        if face in (2, 6):
            return (HULL_FLANK, MAT_METAL, 0.0, "hull")
        if face in (3, 5):
            return (HULL_LOWER, MAT_METAL, 0.0, "hull")
        return (HULL_BELLY, MAT_METAL, 0.0, "hull")

    mb.add_loft(
        hull_rings,
        _hull_style,
        cap_start=(NOZZLE_DARK, MAT_METAL, 0.0, "hull", (0.0, 0.0, -1.0)),
        cap_end=(HULL_TRIM, MAT_METAL, 0.12, "hull", (0.0, 0.0, 1.0)),
    )

    # ------------------------------------------------------------------
    # 2. ICONIC RIBBED-GLASS HYDROPONICS DOME / BIOSPHERE VAULT
    #    Multi-tone botanical conservatory with bronze base sill & vaulted ribs
    # ------------------------------------------------------------------
    dome_z = [-6.8, -3.4, -2.3, 1.1, 2.2, 5.6, 6.7, 10.2]
    dome_scale = [0.68, 0.96, 1.00, 1.02, 1.02, 0.98, 0.92, 0.58]
    dome_rings = []
    for z, s in zip(dome_z, dome_scale):
        w0 = 3.92 * s
        w1 = 3.65 * s
        w2 = 2.65 * s
        w3 = 1.18 * s
        y0 = 3.22
        y1 = 3.30 + 0.55 * s
        y2 = 3.30 + 2.25 * s
        y3 = 3.30 + 3.45 * s
        y4 = 3.30 + 3.85 * s
        dome_rings.append([
            (-w0, y0, z),
            (-w1, y1, z),
            (-w2, y2, z),
            (-w3, y3, z),
            (0.0, y4, z),
            (w3, y3, z),
            (w2, y2, z),
            (w1, y1, z),
            (w0, y0, z),
        ])

    dome_ids = [[mb.add_vert(*p) for p in ring] for ring in dome_rings]
    for i in range(len(dome_rings) - 1):
        is_rib = i in (1, 3, 5)
        r0, r1 = dome_rings[i], dome_rings[i + 1]
        id0, id1 = dome_ids[i], dome_ids[i + 1]
        for j in range(8):
            mx = 0.25 * (r0[j][0] + r0[j + 1][0] + r1[j][0] + r1[j + 1][0])
            my = 0.25 * (r0[j][1] + r0[j + 1][1] + r1[j][1] + r1[j + 1][1])
            hint = (mx, my - 2.6, 0.0)
            if j in (0, 7):
                # Bronze architectural conservatory base sill ring
                col, mat, em, tag = (DOME_SILL if not is_rib else DOME_RIB, MAT_METAL, 0.04, "hull")
            elif is_rib:
                col, mat, em, tag = (DOME_RIB, MAT_METAL, 0.0, "hull")
            elif j in (3, 4):
                # Sunlit warm golden-botanical upper conservatory crest
                col, mat, em, tag = (DOME_CORE, MAT_GLOW, 0.42, "dome_core")
            elif j in (2, 5):
                col, mat, em, tag = (DOME_GLASS_B, MAT_GLOW, 0.36, "dome")
            else:
                col, mat, em, tag = (DOME_GLASS_A, MAT_GLOW, 0.32, "dome")
            mb.add_quad(id0[j], id0[j + 1], id1[j + 1], id1[j], col, mat, em, tag, hint)

    for end_idx, hint_z in ((0, -1.0), (-1, 1.0)):
        ids = dome_ids[end_idx]
        cid = mb.add_vert(0.0, 3.45, dome_z[end_idx])
        for j in range(8):
            is_sill = j in (0, 7)
            mb.add_tri(
                cid, ids[j], ids[j + 1],
                DOME_SILL if is_sill else DOME_GLASS_A,
                MAT_METAL if is_sill else MAT_GLOW,
                0.04 if is_sill else 0.36,
                "hull" if is_sill else "dome",
                (0.0, 0.2, hint_z),
            )

    # ------------------------------------------------------------------
    # 3. TIERED AFT COMMAND BRIDGE & DORSAL COMMS SPIRE
    # ------------------------------------------------------------------
    tower_rings = [
        [(-2.3, 2.8, -8.4), (2.3, 2.8, -8.4), (2.5, 2.3, -19.8), (-2.5, 2.3, -19.8)],
        [(-1.55, 4.75, -10.8), (1.55, 4.75, -10.8), (1.65, 4.35, -20.5), (-1.65, 4.35, -20.5)],
        [(-0.92, 5.60, -12.2), (0.92, 5.60, -12.2), (1.02, 5.30, -19.2), (-1.02, 5.30, -19.2)],
    ]

    def _tower_style(seg: int, face: int):
        # Forward-facing bridge window slit on upper tier!
        if seg == 1 and face == 0:
            return (PROW_GOLD, MAT_GLOW, 0.78, "window")
        if face == 0:
            return (HULL_TRIM, MAT_METAL, 0.08, "hull")
        if face in (1, 3):
            return (TOWER_WALL if seg == 0 else TOWER_DARK, MAT_METAL, 0.0, "hull")
        return (HULL_LOWER, MAT_METAL, 0.0, "hull")

    mb.add_loft(
        tower_rings,
        _tower_style,
        cap_start=None,
        cap_end=(HULL_TOP, MAT_METAL, 0.0, "hull", (0.0, 1.0, 0.0)),
    )

    # Sleek tapered dorsal comms / telemetry fin-spire atop the aft command deck
    spire_rings = [
        [(-0.24, 5.35, -14.2), (0.24, 5.35, -14.2), (0.24, 5.25, -17.6), (-0.24, 5.25, -17.6)],
        [(-0.12, 7.35, -15.6), (0.12, 7.35, -15.6), (0.12, 7.30, -17.1), (-0.12, 7.30, -17.1)],
    ]
    mb.add_loft(
        spire_rings,
        lambda _s, f: (HULL_TRIM if f == 0 else TOWER_DARK, MAT_METAL, 0.06 if f == 0 else 0.0, "hull"),
        cap_start=None,
        cap_end=(HULL_TRIM, MAT_METAL, 0.12, "hull", (0.0, 1.0, 0.0)),
    )

    # ------------------------------------------------------------------
    # 4. SWEPT ARMORED HABITAT WINGS, WINGLETS & OUTBOARD ENGINE NACELLES
    # ------------------------------------------------------------------
    for side in (-1.0, 1.0):
        w_sections = [
            (6.0 * side,    4.5, -14.5,   1.1,  -1.0),
            (12.2 * side,  -2.5, -17.2,   0.65, -0.75),
            (16.8 * side,  -8.5, -18.0,   0.10, -0.55),
        ]
        w_rings = []
        for x, zle, zte, yt, yb in w_sections:
            ym = 0.5 * (yt + yb)
            w_rings.append([
                (x, ym + 0.14, zle),
                (x, yt, 0.65 * zle + 0.35 * zte),
                (x, ym, zte),
                (x, yb, 0.55 * zle + 0.45 * zte),
            ])

        def _wing_style(seg: int, face: int):
            if face == 0:
                return (HULL_TRIM if seg == 0 else HULL_TOP, MAT_METAL, 0.06 if seg == 0 else 0.0, "hull")
            if face == 1:
                return (WING_TOP, MAT_METAL, 0.0, "hull")
            if face == 2:
                return (WING_BOT, MAT_METAL, 0.0, "hull")
            return (HULL_LOWER, MAT_METAL, 0.0, "hull")

        mb.add_loft(
            w_rings,
            _wing_style,
            cap_start=None,
            cap_end=(HULL_TRIM, MAT_METAL, 0.10, "hull", (side, 0.0, 0.0)),
        )

        # Swept vertical wingtip stabilizer winglets
        wx0 = 16.5 * side
        wx1 = 17.5 * side
        wl_rings = [
            [(wx0 - 0.18 * side, -0.35, -9.2), (wx0 + 0.18 * side, -0.35, -9.2),
             (wx0 + 0.18 * side, -0.35, -17.4), (wx0 - 0.18 * side, -0.35, -17.4)],
            [(wx1 - 0.10 * side, 2.05, -13.0), (wx1 + 0.10 * side, 2.05, -13.0),
             (wx1 + 0.10 * side, 1.85, -18.4), (wx1 - 0.10 * side, 1.85, -18.4)],
        ]
        mb.add_loft(
            wl_rings,
            lambda _s, f: (HULL_TRIM if f == 0 else TOWER_WALL, MAT_METAL, 0.06 if f == 0 else 0.0, "hull"),
            cap_start=None,
            cap_end=(HULL_TRIM, MAT_METAL, 0.10, "hull", (0.0, 1.0, 0.0)),
        )

        # Outboard Hover-Descent Engine Nacelle Pod at x = ±13.2
        nx = 13.2 * side
        nac_rings = []
        for nz, rx, ry in ((-18.4, 1.35, 1.00), (-13.0, 1.70, 1.30), (-6.8, 1.15, 0.88)):
            nac_rings.append([
                (nx - rx, 0.0, nz),
                (nx, ry, nz),
                (nx + rx, 0.0, nz),
                (nx, -ry, nz),
            ])
        mb.add_loft(
            nac_rings,
            lambda _s, f: (HULL_TOP if f in (0, 1) else HULL_BELLY, MAT_METAL, 0.0, "hull"),
            cap_start=(ENGINE_CORE, MAT_FLAME, 0.92, "engine", (0.0, 0.0, -1.0)),
            cap_end=(HULL_TRIM, MAT_METAL, 0.10, "hull", (0.0, 0.0, 1.0)),
        )

    # ------------------------------------------------------------------
    # 5. QUAD STERN MAIN THRUSTER BELLS (z = -22.0 .. -24.2)
    # ------------------------------------------------------------------
    rear_thruster_defs = [
        (-2.25,  0.72, -24.2, 1.15),
        ( 2.25,  0.72, -24.2, 1.15),
        (-2.05, -0.88, -24.0, 1.05),
        ( 2.05, -0.88, -24.0, 1.05),
    ]
    for tx, ty, tz, rad in rear_thruster_defs:
        n_rings = []
        for z_pos, r_sc in ((tz + 2.2, rad * 0.78), (tz, rad)):
            n_rings.append([
                (tx + r_sc * math.cos(a), ty + r_sc * math.sin(a), z_pos)
                for a in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5)
            ])
        mb.add_loft(
            n_rings,
            lambda _s, _f: (NOZZLE_DARK, MAT_METAL, 0.0, "hull"),
            cap_start=None,
            cap_end=(ENGINE_CORE, MAT_FLAME, 0.95, "engine", (0.0, 0.0, -1.0)),
        )

    # ------------------------------------------------------------------
    # 6. VENTRAL SCANNER ARRAY RING (glowing belly emitter lens at y = -3.35, z = +4.2)
    # ------------------------------------------------------------------
    sx0, sy0, sz0 = 0.0, -3.28, 4.2
    sc_rings = []
    for dy, rad in ((0.2, 2.35), (-0.42, 1.65)):
        sc_rings.append([
            (sx0 + rad * math.cos(a), sy0 + dy, sz0 + rad * math.sin(a))
            for a in (0.0, math.pi / 3, 2 * math.pi / 3, math.pi, 4 * math.pi / 3, 5 * math.pi / 3)
        ])
    mb.add_loft(
        sc_rings,
        lambda _s, _f: (HULL_LOWER, MAT_METAL, 0.0, "hull"),
        cap_start=None,
        cap_end=(SCAN_EMITTER, MAT_GLOW, 0.92, "window", (0.0, -1.0, 0.0)),
    )

    verts = np.asarray(mb.verts, dtype=np.float32)
    tris = np.asarray(mb.tris, dtype=np.int32)
    colors = np.asarray(mb.cols, dtype=np.float32)
    mat_ids = np.asarray(mb.mats, dtype=np.uint8)
    emissive = np.asarray(mb.emiss, dtype=np.float32)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(raw_n, axis=1, keepdims=True)
    normals = (raw_n / np.maximum(nlen, 1e-6)).astype(np.float32)

    tags = mb.tags
    dome_mask = np.array([t in ("dome", "dome_core") for t in tags], dtype=bool)
    dome_core_mask = np.array([t == "dome_core" for t in tags], dtype=bool)
    window_mask = np.array([t == "window" for t in tags], dtype=bool)
    engine_mask = np.array([t == "engine" for t in tags], dtype=bool)
    conduit_mask = np.array([t == "conduit" for t in tags], dtype=bool)

    rear_thrusters = np.array([
        (-2.25,  0.72, -24.3, 1.15),
        ( 2.25,  0.72, -24.3, 1.15),
        (-2.05, -0.88, -24.1, 1.05),
        ( 2.05, -0.88, -24.1, 1.05),
        (-13.20, 0.00, -18.5, 1.05),
        ( 13.20, 0.00, -18.5, 1.05),
    ], dtype=np.float32)

    hover_thrusters = np.array([
        (-3.8, -3.20, -10.5, 0.85),
        ( 3.8, -3.20, -10.5, 0.85),
        (-13.2, -1.25, -13.0, 0.80),
        ( 13.2, -1.25, -13.0, 0.80),
    ], dtype=np.float32)

    beacons = (
        (-17.6,  2.15, -15.6, (1.00, 0.22, 0.18), 0.00),  # Port red winglet tip
        ( 17.6,  2.15, -15.6, (0.20, 0.96, 1.00), 0.50),  # Starboard cyan winglet tip
        (  0.0,  7.55, -16.3, (1.00, 0.84, 0.42), 0.25),  # Aft comms spire strobe
        (  0.0,  0.40,  25.1, (1.00, 0.84, 0.44), 0.75),  # Prow tip beacon
    )
    beacon_pts = np.array([[b[0], b[1], b[2]] for b in beacons], dtype=np.float32)
    beacon_cols = np.array([b[3] for b in beacons], dtype=np.float32)
    beacon_phases = np.array([b[4] * math.tau for b in beacons], dtype=np.float32)

    ph_pts = []
    ph_cols = []
    for side in (-1.0, 1.0):
        # Clean flank rows of stasis-bay viewport portholes
        for z in (-13.5, -10.8, -8.2, -5.5, -2.8, 0.0, 2.8, 5.5, 8.2, 10.8):
            w = 7.0 - 0.075 * abs(z + 1.0)
            ph_pts.append((side * (w + 0.14), 0.52, z, 0.34))
            ph_cols.append((1.00, 0.80, 0.38))
            ph_pts.append((side * (w + 0.14), -0.62, z, 0.30))
            ph_cols.append((0.36, 0.90, 1.00) if int(abs(z)) % 4 == 0 else (0.98, 0.72, 0.34))
        # Ventral wing-underside architectural strip lights
        for k in range(4):
            u = k / 3.0
            wx = side * (7.2 + u * 5.6)
            wz = 0.8 - u * 12.2
            wy = -1.10 + u * 0.22
            ph_pts.append((wx, wy, wz, 0.34))
            ph_cols.append((0.35, 0.92, 1.00) if k % 2 == 0 else (1.00, 0.78, 0.38))
    # Ventral keel landing guide lights
    for z in (-16.0, -11.5, -6.5, -1.5, 10.5, 15.0):
        ph_pts.append((0.0, -3.32 if abs(z) < 11 else -2.50, z, 0.36))
        ph_cols.append((1.00, 0.80, 0.40) if z > 0 else (0.38, 0.90, 1.00))

    return ArkMesh(
        verts=verts,
        tris=tris,
        colors=colors,
        normals=normals,
        mat_ids=mat_ids,
        emissive=emissive,
        dome_mask=dome_mask,
        window_mask=window_mask,
        engine_mask=engine_mask,
        rear_thrusters=rear_thrusters,
        hover_thrusters=hover_thrusters,
        scanner_origin=np.array([0.0, -3.72, 4.2], dtype=np.float32),
        beacons=beacons,
        portholes=np.asarray(ph_pts, dtype=np.float32),
        porthole_cols=np.asarray(ph_cols, dtype=np.float32),
        beacon_pts=beacon_pts,
        beacon_cols=beacon_cols,
        beacon_phases=beacon_phases,
        dome_core_mask=dome_core_mask,
        conduit_mask=conduit_mask,
    )


def ark_rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Build 3x3 world rotation matrix R (local -> world): R = Ry(yaw) @ Rx(pitch) @ Rz(roll)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp],
            [cp * sr,                 cp * cr,               -sp],
            [-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp],
        ],
        dtype=np.float32,
    )


def transform_points(pts: np.ndarray, pos: np.ndarray, rot: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Transform (N, 3) local points to world space using precomputed rot matrix."""
    return (pts * np.float32(scale)) @ rot.T + pos[None, :]
