"""Exact vectorized analytical Lindholm (1984) double-layer potential BEM matrix assembly.

Uses Van Oosterom & Strackee (1983) signed solid angles and signed heights so the formula is
branch-free and exact on BOTH interior and exterior sides of arbitrary (convex or non-convex)
watertight tetrahedral meshes.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import numpy as np
from .mesh import TetMesh


def signed_solid_angle(r1: np.ndarray, r2: np.ndarray, r3: np.ndarray) -> np.ndarray:
    """Signed solid angle subtended by triangle (r1, r2, r3) as seen from the origin.

    Positive when r1 . (r2 x r3) > 0 (i.e., observer sees triangle with outward normal pointing away).
    Supports arbitrary leading broadcast dimensions (..., 3).
    """
    rho1 = np.linalg.norm(r1, axis=-1)
    rho2 = np.linalg.norm(r2, axis=-1)
    rho3 = np.linalg.norm(r3, axis=-1)
    num = np.einsum("...i,...i->...", r1, np.cross(r2, r3))
    den = (
        rho1 * rho2 * rho3
        + np.einsum("...i,...i->...", r1, r2) * rho3
        + np.einsum("...i,...i->...", r2, r3) * rho1
        + np.einsum("...i,...i->...", r3, r1) * rho2
    )
    return 2.0 * np.arctan2(num, den)


def lindholm_panel_weights(
    x0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    eps_coincide: float = 1e-12,
) -> np.ndarray:
    """Compute exact P1 linear-basis double-layer potential weights W_k(x0), k=0,1,2:

        W_k(x0) = (1 / 4pi) * int_T phi_k(y) * ((y - x0) . n_hat) / |y - x0|^3 dS_y

    where n_hat = ((p2 - p1) x (p3 - p1)) / (2 A) is the triangle unit normal.
    Shapes of x0, p1, p2, p3 must broadcast to (..., 3). Returns (..., 3) float64.
    When x0 coincides with any vertex of the triangle (or is coplanar with h = 0), returns 0.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    p3 = np.asarray(p3, dtype=np.float64)

    e1 = p2 - p1
    e2 = p3 - p2
    e3 = p1 - p3
    s1 = np.linalg.norm(e1, axis=-1)
    s2 = np.linalg.norm(e2, axis=-1)
    s3 = np.linalg.norm(e3, axis=-1)

    cross = np.cross(e1, p3 - p1)
    twice_area = np.linalg.norm(cross, axis=-1)
    n_hat = cross / twice_area[..., None]

    # Outward-in-plane unit edge normals: nu_m = e_hat_m x n_hat
    eh1 = e1 / s1[..., None]
    eh2 = e2 / s2[..., None]
    eh3 = e3 / s3[..., None]
    nu1 = np.cross(eh1, n_hat)
    nu2 = np.cross(eh2, n_hat)
    nu3 = np.cross(eh3, n_hat)

    r1 = p1 - x0
    r2 = p2 - x0
    r3 = p3 - x0
    rho1 = np.linalg.norm(r1, axis=-1)
    rho2 = np.linalg.norm(r2, axis=-1)
    rho3 = np.linalg.norm(r3, axis=-1)

    # Signed height h = (p1 - x0) . n_hat
    h = np.einsum("...i,...i->...", r1, n_hat)

    # Mask out singular/coplanar cases where x0 is on a vertex or h == 0
    char_len = np.maximum(s1, np.maximum(s2, s3))
    coincide = (
        (rho1 <= eps_coincide * char_len)
        | (rho2 <= eps_coincide * char_len)
        | (rho3 <= eps_coincide * char_len)
        | (np.abs(h) <= 1e-14 * char_len)
    )

    omega = signed_solid_angle(r1, r2, r3)

    # Safe edge logs q_m = ln((rho_a + rho_b + s_m) / (rho_a + rho_b - s_m))
    def safe_q(ra, rb, sm):
        num = ra + rb + sm
        den = np.where(coincide, 1.0, np.maximum(ra + rb - sm, 1e-300))
        return np.where(coincide, 0.0, np.log(num / den))

    q1 = safe_q(rho1, rho2, s1)
    q2 = safe_q(rho2, rho3, s2)
    q3 = safe_q(rho3, rho1, s3)

    # Signed distances eta_m = (p_m - x0) . nu_m
    eta1 = np.einsum("...i,...i->...", r1, nu1)
    eta2 = np.einsum("...i,...i->...", r2, nu2)
    eta3 = np.einsum("...i,...i->...", r3, nu3)

    # Dot products between edge normals: nu_a . nu_b = eh_a . eh_b (since both perp to n_hat)
    g12 = np.einsum("...i,...i->...", nu1, nu2)
    g23 = np.einsum("...i,...i->...", nu2, nu3)
    g31 = np.einsum("...i,...i->...", nu3, nu1)

    inv_8piA = 1.0 / (4.0 * np.pi * twice_area)

    # W_0 (for p1, opposite edge 2), W_1 (for p2, opposite edge 3), W_2 (for p3, opposite edge 1)
    w0 = inv_8piA * s2 * (eta2 * omega + h * (g12 * q1 + q2 + g23 * q3))
    w1 = inv_8piA * s3 * (eta3 * omega + h * (g31 * q1 + g23 * q2 + q3))
    w2 = inv_8piA * s1 * (eta1 * omega + h * (q1 + g12 * q2 + g31 * q3))

    W = np.stack([w0, w1, w2], axis=-1)
    return np.where(coincide[..., None], 0.0, W)


def interior_solid_angles(mesh: TetMesh) -> np.ndarray:
    """Compute exact interior solid angle Omega(x_i) at every boundary node from incident tetrahedra."""
    coords = mesh.coords
    tets = mesh.tets
    omega_all = np.zeros(mesh.n_nodes, dtype=np.float64)

    # For each positively oriented tet (0,1,2,3), compute solid angle at each of its 4 vertices
    # Opposite outward faces from vertex a:
    local_opp = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], dtype=np.int64)
    for a in range(4):
        va = coords[tets[:, a]]
        f = local_opp[a]
        r1 = coords[tets[:, f[0]]] - va
        r2 = coords[tets[:, f[1]]] - va
        r3 = coords[tets[:, f[2]]] - va
        ang = signed_solid_angle(r1, r2, r3)
        np.add.at(omega_all, tets[:, a], ang)

    return omega_all[mesh.bnode_ids]


def assemble_bem(
    mesh: TetMesh,
    cache_path: str | Path | None = None,
    chunk_size: int = 256,
) -> np.ndarray:
    """Assemble the exact (Nb, Nb) Fredkin-Koehler double-layer potential matrix B.

    Uses the interior-limit double-layer convention:
        u_2(x_0) = (1/4pi) int_{dOmega} u_1(y) ((x_0 - y) . n_hat) / |x_0 - y|^3 dS + (Omega(x_0)/4pi - 1) u_1(x_0).
    Satisfies B @ 1 == -1 identically (so u_1 + u_2 is strictly invariant under u_1 -> u_1 + const).
    """
    if cache_path is not None:
        cp = Path(cache_path)
        digest = sha256(b"ferrofem-lindholm-v1")
        for a in (mesh.coords, mesh.tets, mesh.bnode_ids, mesh.face_bidx):
            digest.update(str((a.shape, a.dtype.str)).encode())
            digest.update(np.ascontiguousarray(a))
        key = digest.hexdigest()
        if cp.exists():
            with np.load(cp, allow_pickle=False) as data:
                if "mesh_key" in data and str(data["mesh_key"]) == key:
                    cached = data["B"]
                    if cached.shape == (mesh.n_bnodes, mesh.n_bnodes) and np.isfinite(cached).all():
                        return cached

    nb = mesh.n_bnodes
    bcoords = mesh.coords[mesh.bnode_ids]       # (Nb, 3)
    fb = mesh.face_bidx                         # (Nf, 3)
    p1 = bcoords[fb[:, 0]][None, :, :]          # (1, Nf, 3)
    p2 = bcoords[fb[:, 1]][None, :, :]
    p3 = bcoords[fb[:, 2]][None, :, :]

    B = np.zeros((nb, nb), dtype=np.float64)
    for start in range(0, nb, chunk_size):
        end = min(start + chunk_size, nb)
        x0 = bcoords[start:end, None, :]        # (C, 1, 3)
        W = lindholm_panel_weights(x0, p1, p2, p3)  # (C, Nf, 3)
        # Scatter-subtract W[:, :, k] (since W uses (y - x0).n, whereas Fredkin-Koehler uses (x0 - y).n)
        rows = np.arange(end - start)[:, None]
        for k in range(3):
            np.add.at(B[start:end], (rows, fb[:, k][None, :]), -W[:, :, k])

    # Add exact diagonal jump term (Omega(x_i) / 4pi - 1)
    omega_b = interior_solid_angles(mesh)
    B[np.arange(nb), np.arange(nb)] += omega_b / (4.0 * np.pi) - 1.0

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with cp.open("wb") as stream:
            np.savez(stream, B=B, n_bnodes=nb, n_faces=mesh.n_faces, mesh_key=key)

    return B
