"""Tetrahedral mesh I/O (.pat) and geometric preprocessing for ferrofem."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np


_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?")


@dataclass
class TetMesh:
    """P1 tetrahedral mesh with outward-oriented boundary faces."""

    coords: np.ndarray        # (N, 3) float64, meters
    tets: np.ndarray          # (Ne, 4) int64, positively oriented (signed vol > 0)
    subdomains: np.ndarray    # (Ne,) int64
    vols: np.ndarray          # (Ne,) float64, positive tetrahedron volumes
    node_vols: np.ndarray     # (N,) float64, lumped nodal volumes (sum = total_vol)
    faces: np.ndarray         # (Nf, 3) int64, global node indices, outward normal
    bnode_ids: np.ndarray     # (Nb,) int64, sorted unique boundary global node indices
    face_bidx: np.ndarray     # (Nf, 3) int64, boundary-local indices in [0, Nb)
    face_normals: np.ndarray  # (Nf, 3) float64, outward unit normals
    face_areas: np.ndarray    # (Nf,) float64, triangle areas

    @property
    def n_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def n_tets(self) -> int:
        return int(self.tets.shape[0])

    @property
    def n_bnodes(self) -> int:
        return int(self.bnode_ids.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def total_volume(self) -> float:
        return float(self.vols.sum())


def build_tet_mesh(coords: np.ndarray, tets: np.ndarray, subdomains: np.ndarray | None = None) -> TetMesh:
    """Validate orientation, compute volumes, and extract outward-oriented boundary faces."""
    coords = np.asarray(coords, dtype=np.float64)
    tets = np.asarray(tets, dtype=np.int64).copy()
    n_nodes = coords.shape[0]
    n_tets = tets.shape[0]
    if subdomains is None:
        subdomains = np.ones(n_tets, dtype=np.int64)
    else:
        subdomains = np.asarray(subdomains, dtype=np.int64)

    # Ensure positive orientation: det([p1-p0, p2-p0, p3-p0]) > 0
    p0 = coords[tets[:, 0]]
    p1 = coords[tets[:, 1]]
    p2 = coords[tets[:, 2]]
    p3 = coords[tets[:, 3]]
    signed_vol6 = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    neg = signed_vol6 < 0.0
    if np.any(neg):
        tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
        signed_vol6[neg] = -signed_vol6[neg]
    if np.any(signed_vol6 <= 0.0):
        raise ValueError(f"Mesh contains {int((signed_vol6 <= 0).sum())} degenerate tetrahedra.")

    vols = signed_vol6 / 6.0
    node_vols = np.zeros(n_nodes, dtype=np.float64)
    for k in range(4):
        np.add.at(node_vols, tets[:, k], 0.25 * vols)

    # Extract all 4 faces per positively oriented tet with OUTWARD orientation:
    # For tet (0,1,2,3) with (p1-p0).((p2-p0)x(p3-p0)) > 0:
    #   opposite 0: (1, 2, 3) -> outward
    #   opposite 1: (0, 3, 2) -> outward
    #   opposite 2: (0, 1, 3) -> outward
    #   opposite 3: (0, 2, 1) -> outward
    local_faces = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], dtype=np.int64)
    all_faces = tets[:, local_faces].reshape(-1, 3)
    sorted_faces = np.sort(all_faces, axis=1)

    # Boundary faces appear exactly once across all tetrahedra
    _, idx_first, counts = np.unique(sorted_faces, axis=0, return_index=True, return_counts=True)
    b_mask = counts == 1
    faces = all_faces[idx_first[b_mask]]

    # Compute outward unit normals and areas
    v0 = coords[faces[:, 0]]
    v1 = coords[faces[:, 1]]
    v2 = coords[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    twice_area = np.linalg.norm(cross, axis=1)
    if np.any(twice_area <= 0.0):
        raise ValueError("Degenerate boundary face encountered.")
    face_areas = 0.5 * twice_area
    face_normals = cross / twice_area[:, None]

    bnode_ids = np.unique(faces.ravel())
    global_to_b = np.full(n_nodes, -1, dtype=np.int64)
    global_to_b[bnode_ids] = np.arange(len(bnode_ids), dtype=np.int64)
    face_bidx = global_to_b[faces]

    return TetMesh(
        coords=coords,
        tets=tets,
        subdomains=subdomains,
        vols=vols,
        node_vols=node_vols,
        faces=faces,
        bnode_ids=bnode_ids,
        face_bidx=face_bidx,
        face_normals=face_normals,
        face_areas=face_areas,
    )


def read_pat(path: str | Path, scale: float = 1e-6) -> TetMesh:
    """Read a Patran neutral (.pat) tetrahedral mesh (MERRILL convention: coordinates in um, scale=1e-6 -> m)."""
    path = Path(path)
    lines = path.read_text().splitlines()
    node_map: dict[int, list[float]] = {}
    tets_raw: list[tuple[int, int, int, int]] = []
    subs_raw: list[int] = []

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        hdr = lines[i].split()
        if not hdr:
            i += 1
            continue
        pkt = int(hdr[0])
        if pkt == 99:
            break
        kc = int(hdr[3]) if len(hdr) > 3 else 0
        if pkt == 1:
            nid = int(hdr[1])
            vals = [float(x) for x in _FLOAT_RE.findall(lines[i + 1])]
            if len(vals) != 3:
                raise ValueError(f"Failed to parse node {nid} coordinates: {lines[i + 1]!r}")
            node_map[nid] = vals
            i += 1 + kc
        elif pkt == 2:
            shape = int(hdr[2])
            if shape == 5:  # 4-node tetrahedron
                info = lines[i + 1].split()
                sub_id = int(info[2]) if len(info) > 2 else 1
                conn = [int(x) for x in lines[i + 2].split()[:4]]
                tets_raw.append((conn[0], conn[1], conn[2], conn[3]))
                subs_raw.append(sub_id)
            i += 1 + kc
        else:
            i += 1 + kc

    sorted_ids = sorted(node_map.keys())
    id_to_idx = {nid: idx for idx, nid in enumerate(sorted_ids)}
    coords = np.array([node_map[nid] for nid in sorted_ids], dtype=np.float64) * float(scale)
    tets = np.array([[id_to_idx[a], id_to_idx[b], id_to_idx[c], id_to_idx[d]] for a, b, c, d in tets_raw], dtype=np.int64)
    subdomains = np.array(subs_raw, dtype=np.int64)
    return build_tet_mesh(coords, tets, subdomains)


def make_cube_mesh(length_m: float, n: int) -> TetMesh:
    """Build a watertight 6-tet-per-voxel tetrahedral mesh of [0, length_m]^3 with n subdivisions per edge."""
    lin = np.linspace(0.0, float(length_m), n + 1)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    m = n + 1

    def vid(ix, iy, iz):
        return (ix * m + iy) * m + iz

    # Kuhn triangulation (6 tets per cube, conforms across shared faces)
    tets = []
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                v000 = vid(ix, iy, iz)
                v100 = vid(ix + 1, iy, iz)
                v010 = vid(ix, iy + 1, iz)
                v110 = vid(ix + 1, iy + 1, iz)
                v001 = vid(ix, iy, iz + 1)
                v101 = vid(ix + 1, iy, iz + 1)
                v011 = vid(ix, iy + 1, iz + 1)
                v111 = vid(ix + 1, iy + 1, iz + 1)
                tets.extend([
                    (v000, v100, v110, v111),
                    (v000, v100, v111, v101),
                    (v000, v101, v111, v001),
                    (v000, v010, v111, v110),
                    (v000, v010, v011, v111),
                    (v000, v001, v111, v011),
                ])
    return build_tet_mesh(coords, np.array(tets, dtype=np.int64))


def make_sphere_mesh(diameter_m: float, n_sub: int = 2, n_rad: int = 2) -> TetMesh:
    """Build a smooth, staircasing-free tetrahedral sphere mesh by radial extrusion of a subdivided icosahedron.

    n_sub=2, n_rad=2 -> ~320 faces, ~325 nodes; n_sub=3, n_rad=3 -> ~1,280 faces, ~1,927 nodes.
    """
    R = 0.5 * float(diameter_m)
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    tris = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int64)

    # Loop-subdivide surface triangles on unit sphere
    for _ in range(n_sub):
        edge_mid: dict[tuple[int, int], int] = {}
        new_verts = list(verts)
        new_tris = []

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key not in edge_mid:
                v = new_verts[a] + new_verts[b]
                v = v / np.linalg.norm(v)
                edge_mid[key] = len(new_verts)
                new_verts.append(v)
            return edge_mid[key]

        for a, b, c in tris:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_tris.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.array(new_verts, dtype=np.float64)
        tris = np.array(new_tris, dtype=np.int64)

    # Ensure outward orientation on unit sphere
    c_tri = verts[tris].mean(axis=1)
    n_tri = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    flip = np.einsum("ij,ij->i", c_tri, n_tri) < 0.0
    if np.any(flip):
        tris[flip, 1], tris[flip, 2] = tris[flip, 2].copy(), tris[flip, 1].copy()

    # Radial shells: center (index 0) + n_rad concentric shells at r_k = R * k / n_rad
    n_surf = len(verts)
    coords_list = [np.zeros((1, 3), dtype=np.float64)]
    for k in range(1, n_rad + 1):
        coords_list.append((R * k / n_rad) * verts)
    coords = np.vstack(coords_list)

    tets = []
    # Innermost core: connect center (0) to shell 1
    off1 = 1
    for a, b, c in tris:
        tets.append((0, off1 + int(a), off1 + int(b), off1 + int(c)))

    # Between shell k and shell k+1: split each triangular prism into 3 conforming tets
    # Using canonical vertex-ID ordering (a < b < c on surface) guarantees shared quad diagonals conform!
    for k in range(1, n_rad):
        o_in = 1 + (k - 1) * n_surf
        o_out = 1 + k * n_surf
        for tri in tris:
            # Sort local indices so prism diagonal choice depends ONLY on the 2 shared edge vertex IDs
            a, b, c = sorted(int(x) for x in tri)
            a0, b0, c0 = o_in + a, o_in + b, o_in + c
            a1, b1, c1 = o_out + a, o_out + b, o_out + c
            tets.extend([
                (a0, b0, c0, c1),
                (a0, b0, c1, b1),
                (a0, b1, c1, a1),
            ])

    return build_tet_mesh(coords, np.array(tets, dtype=np.int64))


def make_disk_mesh(
    diameter_m: float,
    height_m: float,
    n_rad: int = 14,
    n_z: int = 5,
    shape: str = "disk",
) -> TetMesh:
    """Build a watertight, staircasing-free tetrahedral mesh of a circular disk or hexagonal plate.

    Uses a 6-sector concentric ring triangulation in the xy-plane (all triangles nearly
    equilateral, zero polar slivers at r=0) extruded along z in [-height_m/2, +height_m/2]
    with canonical vertex-ID prism-to-3-tet splitting so all shared faces strictly conform.

    Parameters
    ----------
    diameter_m : float
        Outer diameter (for 'disk') or corner-to-corner diameter (for 'hex') in meters.
    height_m : float
        Plate thickness along z in meters.
    n_rad : int
        Number of concentric radial rings (default 14 -> dr = R/14; for D=240 nm, dr=8.57 nm).
    n_z : int
        Number of vertical layers along z (default 5 -> dz = h/5; for h=40 nm, dz=8.0 nm).
    shape : {"disk", "hex"}
        "disk" for a smooth circular cylinder (Roberts et al., 2017); "hex" for a regular
        hexagonal platelet.
    """
    if n_rad < 1 or n_z < 1:
        raise ValueError(f"n_rad and n_z must be >= 1, got n_rad={n_rad}, n_z={n_z}.")
    if shape not in ("disk", "hex"):
        raise ValueError(f"Unsupported shape={shape!r}; expected 'disk' or 'hex'.")

    R = 0.5 * float(diameter_m)
    H = float(height_m)

    # 1. Build 2D concentric-ring vertices in the xy-plane
    xy_list = [[0.0, 0.0]]
    ring_start = [0]
    for k in range(1, n_rad + 1):
        ring_start.append(len(xy_list))
        rk = R * k / n_rad
        if shape == "disk":
            for j in range(6 * k):
                phi = 2.0 * np.pi * j / (6 * k)
                xy_list.append([rk * np.cos(phi), rk * np.sin(phi)])
        else:
            for s in range(6):
                a0 = s * (np.pi / 3.0)
                a1 = (s + 1) * (np.pi / 3.0)
                c0x, c0y = rk * np.cos(a0), rk * np.sin(a0)
                c1x, c1y = rk * np.cos(a1), rk * np.sin(a1)
                for t in range(k):
                    frac = t / k
                    xy_list.append([(1.0 - frac) * c0x + frac * c1x, (1.0 - frac) * c0y + frac * c1y])

    xy = np.asarray(xy_list, dtype=np.float64)
    n_2d = xy.shape[0]

    # 2. Build conforming 2D triangles across concentric rings
    tris_2d = []
    r1 = ring_start[1]
    for s in range(6):
        tris_2d.append((0, r1 + s, r1 + ((s + 1) % 6)))
    for k in range(2, n_rad + 1):
        ri = ring_start[k - 1]
        ro = ring_start[k]
        ni = 6 * (k - 1)
        no = 6 * k
        for s in range(6):
            for t in range(k):
                i0 = ri + ((s * (k - 1) + t) % ni)
                o0 = ro + ((s * k + t) % no)
                o1 = ro + ((s * k + t + 1) % no)
                tris_2d.append((i0, o0, o1))
                if t < k - 1:
                    i1 = ri + ((s * (k - 1) + t + 1) % ni)
                    tris_2d.append((i0, o1, i1))

    # 3. Extrude along z in [-H/2, +H/2] and split each prism into 3 conforming tets
    z_vals = np.linspace(-0.5 * H, 0.5 * H, n_z + 1)
    coords_layers = [
        np.column_stack([xy, np.full(n_2d, z, dtype=np.float64)])
        for z in z_vals
    ]
    coords = np.vstack(coords_layers)

    tets = []
    for iz in range(n_z):
        o_bot = iz * n_2d
        o_top = (iz + 1) * n_2d
        for tri in tris_2d:
            a, b, c = sorted(tri)
            a0, b0, c0 = o_bot + a, o_bot + b, o_bot + c
            a1, b1, c1 = o_top + a, o_top + b, o_top + c
            tets.extend([
                (a0, b0, c0, c1),
                (a0, b0, c1, b1),
                (a0, b1, c1, a1),
            ])

    return build_tet_mesh(coords, np.array(tets, dtype=np.int64))


def merge_meshes(meshes: list[TetMesh], shifts: list[tuple[float, float, float]] | None = None) -> TetMesh:
    """Combine multiple disjoint TetMeshes into a single multi-grain TetMesh with distinct subdomain IDs 1..M."""
    coords_list = []
    tets_list = []
    subs_list = []
    node_offset = 0
    for idx, m in enumerate(meshes):
        c = m.coords.copy()
        if shifts is not None:
            c = c + np.asarray(shifts[idx], dtype=np.float64)[None, :]
        coords_list.append(c)
        tets_list.append(m.tets + node_offset)
        subs_list.append(np.full(m.n_tets, idx + 1, dtype=np.int64))
        node_offset += m.n_nodes
    return build_tet_mesh(np.vstack(coords_list), np.vstack(tets_list), np.concatenate(subs_list))
