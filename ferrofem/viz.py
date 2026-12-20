"""Zero-dependency, publication-grade 3D visualization, differential topology, and synthetic microscopy for FerroFEM.

Covers three scientific pillars:
1. Magnetism: P1 FEM divergence (-div m volume charge), curl/vorticity, exchange density |grad m|^2,
   surface poles, internal RK4 magnetization streamlines, and mesh-free Coulomb exterior stray field lines.
2. Topology: 3D curved vortex core filament, Bloch-point polarity-flip detector, axial topological
   charge profile Q(z), helicity m.(curl m), emergent magnetic field Omega, and S^2 Bloch-sphere map.
3. Imaging: Synthetic MFM (dHz/dz at lift height), synthetic Off-Axis Electron Holography / LTEM
   (projected induction + FFT-exact Aharonov-Bohm magnetic phase contours), and live 2D slice vectors.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .mesh import TetMesh


def _tet_grad_phi(mesh: TetMesh) -> np.ndarray:
    """Compute P1 shape-function gradients grad_phi of shape (Ne, 4, 3) on each tetrahedron."""
    coords = mesh.coords
    tets = mesh.tets
    vols = mesh.vols
    local_faces = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], dtype=np.int64)
    grad_phi = np.empty((mesh.n_tets, 4, 3), dtype=np.float64)
    inv_6v = 1.0 / (6.0 * vols)
    for a in range(4):
        f = local_faces[a]
        p_i = coords[tets[:, f[0]]]
        p_j = coords[tets[:, f[1]]]
        p_k = coords[tets[:, f[2]]]
        grad_phi[:, a, :] = -np.cross(p_j - p_i, p_k - p_i) * inv_6v[:, None]
    return grad_phi


def _lump_tet_to_nodes(mesh: TetMesh, tet_val: np.ndarray) -> np.ndarray:
    """Volume-weighted L2-lumped projection of elementwise values (Ne, ...) to nodes (N, ...)."""
    tets = mesh.tets
    w = 0.25 * mesh.vols
    out_shape = (mesh.n_nodes,) + tet_val.shape[1:]
    acc = np.zeros(out_shape, dtype=np.float64)
    if tet_val.ndim == 1:
        wv = w * tet_val
        for a in range(4):
            np.add.at(acc, tets[:, a], wv)
        return acc / np.maximum(mesh.node_vols, 1e-300)
    wv = w[:, None] * tet_val
    for a in range(4):
        np.add.at(acc, tets[:, a], wv)
    return acc / np.maximum(mesh.node_vols[:, None], 1e-300)


def compute_field_diagnostics(
    mesh: TetMesh,
    m: np.ndarray,
    grad_phi: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact P1 FEM differential & topological diagnostics of magnetization `m` (SI units)."""
    m = np.asarray(m, dtype=np.float64)
    if m.shape != (mesh.n_nodes, 3):
        raise ValueError(f"Expected m of shape {(mesh.n_nodes, 3)}, got {m.shape}")

    if grad_phi is None:
        grad_phi = _tet_grad_phi(mesh)

    m_tet = m[mesh.tets]
    m_bar = 0.25 * np.sum(m_tet, axis=1)
    J = np.einsum("tna,tnb->tab", m_tet, grad_phi)

    div_t = J[:, 0, 0] + J[:, 1, 1] + J[:, 2, 2]
    curl_t = np.column_stack([
        J[:, 2, 1] - J[:, 1, 2],
        J[:, 0, 2] - J[:, 2, 0],
        J[:, 1, 0] - J[:, 0, 1],
    ])
    curl_mag_t = np.linalg.norm(curl_t, axis=1)
    hel_t = np.sum(m_bar * curl_t, axis=1)
    grad_sq_t = np.sum(J * J, axis=(1, 2))

    dm_dx, dm_dy, dm_dz = J[:, :, 0], J[:, :, 1], J[:, :, 2]
    omega_t = np.column_stack([
        np.sum(m_bar * np.cross(dm_dy, dm_dz), axis=1),
        np.sum(m_bar * np.cross(dm_dz, dm_dx), axis=1),
        np.sum(m_bar * np.cross(dm_dx, dm_dy), axis=1),
    ])
    topo_t = np.linalg.norm(omega_t, axis=1)

    div_n = _lump_tet_to_nodes(mesh, div_t)
    return {
        "div_m": div_n,
        "vol_charge": -div_n,
        "curl_m": _lump_tet_to_nodes(mesh, curl_t),
        "curl_mag": _lump_tet_to_nodes(mesh, curl_mag_t),
        "helicity": _lump_tet_to_nodes(mesh, hel_t),
        "grad_sq": _lump_tet_to_nodes(mesh, grad_sq_t),
        "emergent_B": _lump_tet_to_nodes(mesh, omega_t),
        "topo_density": _lump_tet_to_nodes(mesh, topo_t),
        "_div_tet": div_t,
        "_omega_tet": omega_t,
    }


def extract_vortex_core(
    mesh: TetMesh,
    m: np.ndarray,
    diag: Mapping[str, np.ndarray] | None = None,
    n_slices: int = 24,
    axis: int = 2,
) -> dict[str, np.ndarray]:
    """Extract a smooth 3D vortex core filament, axial Q(z) profile, and Bloch-point flips."""
    m = np.asarray(m, dtype=np.float64)
    if diag is None:
        diag = compute_field_diagnostics(mesh, m)

    coords = mesh.coords
    t_pts = coords[mesh.tets].mean(axis=1)
    m_bar = m[mesh.tets].mean(axis=1)
    curl_mag = diag["curl_mag"][mesh.tets].mean(axis=1)
    hel = diag["helicity"][mesh.tets].mean(axis=1)
    topo = diag["topo_density"][mesh.tets].mean(axis=1)
    omega_t = diag["_omega_tet"] if "_omega_tet" in diag else diag["emergent_B"][mesh.tets].mean(axis=1)
    vols = mesh.vols

    c_max = float(np.max(curl_mag))
    if c_max < 1e-12:
        return {
            "points": np.zeros((0, 3), dtype=np.float64),
            "mz": np.zeros(0, dtype=np.float64),
            "helicity": np.zeros(0, dtype=np.float64),
            "q_profile": np.zeros(0, dtype=np.float64),
            "z_fracs": np.zeros(0, dtype=np.float64),
            "bloch_points": np.zeros((0, 3), dtype=np.float64),
        }

    c_norm = curl_mag / c_max
    t_max = float(np.max(topo))
    t_norm = (topo / t_max) if t_max > 1e-12 else np.zeros_like(c_norm)
    score = (c_norm ** 4 + 0.5 * (t_norm ** 2)) * vols

    ax_vals = t_pts[:, axis]
    z_min, z_max = float(ax_vals.min()), float(ax_vals.max())
    dz = (z_max - z_min) / max(n_slices, 1)
    edges = np.linspace(z_min, z_max, n_slices + 1)

    pts, mz_list, hel_list, q_list, zf_list = [], [], [], [], []
    for k in range(n_slices):
        lo = edges[k]
        hi = edges[k + 1] + (1e-15 if k == n_slices - 1 else 0.0)
        mask = (ax_vals >= lo) & (ax_vals < hi)
        if not np.any(mask):
            continue
        w = score[mask]
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            continue
        w /= w_sum
        pts.append(np.sum(w[:, None] * t_pts[mask], axis=0))
        m_loc = np.sum(w[:, None] * m_bar[mask], axis=0)
        m_loc_n = float(np.linalg.norm(m_loc))
        mz_list.append(float(m_loc[axis] / m_loc_n) if m_loc_n > 1e-12 else 0.0)
        hel_list.append(float(np.sum(w * hel[mask])))
        # Exact slice skyrmion/vortex number: Q_slice = (1 / 4pi) * (1/dz) * sum_{T in slab} V_T * Omega_axis
        q_slice = float(np.sum(vols[mask] * omega_t[mask, axis])) / (4.0 * np.pi * max(dz, 1e-30))
        q_list.append(q_slice)
        zf_list.append((k + 0.5) / n_slices)

    if len(pts) < 2:
        return {
            "points": np.zeros((0, 3), dtype=np.float64),
            "mz": np.zeros(0, dtype=np.float64),
            "helicity": np.zeros(0, dtype=np.float64),
            "q_profile": np.zeros(0, dtype=np.float64),
            "z_fracs": np.zeros(0, dtype=np.float64),
            "bloch_points": np.zeros((0, 3), dtype=np.float64),
        }

    pts_arr = np.asarray(pts, dtype=np.float64)
    mz_arr = np.asarray(mz_list, dtype=np.float64)
    hel_arr = np.asarray(hel_list, dtype=np.float64)
    q_arr = np.asarray(q_list, dtype=np.float64)
    zf_arr = np.asarray(zf_list, dtype=np.float64)

    if len(pts_arr) >= 4:
        for _ in range(2):
            sm = pts_arr.copy()
            sm[1:-1] = 0.25 * pts_arr[:-2] + 0.5 * pts_arr[1:-1] + 0.25 * pts_arr[2:]
            pts_arr = sm

    bps = []
    for k in range(len(mz_arr) - 1):
        if mz_arr[k] * mz_arr[k + 1] < 0.0:
            t = abs(mz_arr[k]) / (abs(mz_arr[k]) + abs(mz_arr[k + 1]))
            bps.append((1.0 - t) * pts_arr[k] + t * pts_arr[k + 1])

    return {
        "points": pts_arr,
        "mz": mz_arr,
        "helicity": hel_arr,
        "q_profile": q_arr,
        "z_fracs": zf_arr,
        "bloch_points": np.asarray(bps, dtype=np.float64).reshape(-1, 3),
    }


def _gaussian_smooth_2d(grid: np.ndarray, sigma: float = 1.1) -> np.ndarray:
    """Separable 2D Gaussian blur using pure NumPy."""
    rad = max(1, int(np.ceil(2.5 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (x / sigma) ** 2)
    ker /= ker.sum()
    tmp = np.apply_along_axis(lambda r: np.convolve(r, ker, mode="same"), 0, grid)
    return np.apply_along_axis(lambda r: np.convolve(r, ker, mode="same"), 1, tmp)


def compute_imaging_maps(
    mesh: TetMesh,
    m: np.ndarray,
    diag: Mapping[str, np.ndarray] | None = None,
    grid_n: int = 36,
    mfm_lift_frac: float = 0.28,
) -> dict[str, np.ndarray]:
    """Compute synthetic experimental microscopy maps (MFM + Off-Axis Electron Holography / LTEM).

    Returns a dict with `(grid_n, grid_n)` 2D arrays:
    - `mfm_dHz_dz`: Simulated MFM phase-shift signal `d(H_z)/dz` at height `z_max + mfm_lift_frac * span`.
    - `holo_phase`: Simulated Aharonov-Bohm projected magnetic phase `Phi_mag(x, y)` (normalized).
    - `proj_mx`, `proj_my`: Thickness-integrated projected in-plane magnetization (LTEM / DPC).
    """
    m = np.asarray(m, dtype=np.float64)
    if diag is None:
        diag = compute_field_diagnostics(mesh, m)

    coords = mesh.coords
    c_min = coords.min(axis=0)
    c_max = coords.max(axis=0)
    center = 0.5 * (c_min + c_max)
    span = float(np.max(c_max - c_min))
    half = 0.65 * span

    xs = np.linspace(center[0] - half, center[0] + half, grid_n)
    ys = np.linspace(center[1] - half, center[1] + half, grid_n)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    z_scan = c_max[2] + mfm_lift_frac * span
    scan_pts = np.column_stack([XX.ravel(), YY.ravel(), np.full(grid_n * grid_n, z_scan)])

    # 1. Exact Coulomb MFM force-gradient d(H_z)/dz from surface poles + volume charges
    f_pts = coords[mesh.faces].mean(axis=1)
    f_m = m[mesh.faces].mean(axis=1)
    q_surf = mesh.face_areas * np.sum(f_m * mesh.face_normals, axis=1)

    t_pts = coords[mesh.tets].mean(axis=1)
    div_t = diag["_div_tet"] if "_div_tet" in diag else diag["div_m"][mesh.tets].mean(axis=1)
    q_vol = -mesh.vols * div_t

    src_pts = np.vstack([f_pts, t_pts])
    src_q = np.concatenate([q_surf, q_vol])
    q_tol = 1e-6 * float(np.max(np.abs(src_q))) if len(src_q) > 0 else 0.0
    keep = np.abs(src_q) > q_tol
    if np.any(keep):
        sp = src_pts[keep]
        sq = src_q[keep]
        soft2 = (0.02 * span) ** 2
        out_mfm = np.empty(len(scan_pts), dtype=np.float64)
        # Process in small chunks to keep memory tiny
        for s0 in range(0, len(scan_pts), 256):
            p_blk = scan_pts[s0:s0 + 256]
            diff = p_blk[:, None, :] - sp[None, :, :]
            r2 = np.sum(diff * diff, axis=2) + soft2
            dz = diff[:, :, 2]
            # d/dz (dz / r^3) = (r^2 - 3 dz^2) / r^5
            kern = (r2 - 3.0 * dz * dz) / (r2 * r2 * np.sqrt(r2))
            out_mfm[s0:s0 + 256] = (kern @ sq) / (4.0 * np.pi)
        mfm_map = out_mfm.reshape(grid_n, grid_n)
    else:
        mfm_map = np.zeros((grid_n, grid_n), dtype=np.float64)

    # 2. Synthetic Off-Axis Electron Holography / LTEM (beam along z):
    # Deposit thickness-integrated (Mx, My) on 2D grid, smooth, and solve 2D Poisson for Phi_mag
    proj_mx = np.zeros((grid_n, grid_n), dtype=np.float64)
    proj_my = np.zeros((grid_n, grid_n), dtype=np.float64)
    m_bar = m[mesh.tets].mean(axis=1)
    ix = np.clip(((t_pts[:, 0] - (center[0] - half)) / (2.0 * half) * (grid_n - 1)).astype(int), 0, grid_n - 1)
    iy = np.clip(((t_pts[:, 1] - (center[1] - half)) / (2.0 * half) * (grid_n - 1)).astype(int), 0, grid_n - 1)
    np.add.at(proj_mx, (iy, ix), mesh.vols * m_bar[:, 0])
    np.add.at(proj_my, (iy, ix), mesh.vols * m_bar[:, 1])

    proj_mx = _gaussian_smooth_2d(proj_mx, sigma=1.15)
    proj_my = _gaussian_smooth_2d(proj_my, sigma=1.15)

    # Exact FFT solution of nabla^2 Phi_mag = d(My)/dx - d(Mx)/dy (Aharonov-Bohm phase)
    kx = np.fft.fftfreq(grid_n) * (2.0 * np.pi)
    ky = np.fft.fftfreq(grid_n) * (2.0 * np.pi)
    KX, KY = np.meshgrid(kx, ky, indexing="xy")
    k2 = KX * KX + KY * KY
    k2[0, 0] = 1.0
    rhs_k = 1j * KX * np.fft.fft2(proj_my) - 1j * KY * np.fft.fft2(proj_mx)
    phi_k = -rhs_k / k2
    phi_k[0, 0] = 0.0
    holo_phase = np.real(np.fft.ifft2(phi_k))

    return {
        "mfm_dHz_dz": mfm_map,
        "holo_phase": holo_phase,
        "proj_mx": proj_mx,
        "proj_my": proj_my,
    }


class _TetFieldInterpolator:
    """Fast exact P1 barycentric interpolator on a tetrahedral mesh."""

    def __init__(self, mesh: TetMesh):
        self.coords = mesh.coords
        self.tets = mesh.tets
        p0 = self.coords[self.tets[:, 0]]
        p1 = self.coords[self.tets[:, 1]]
        p2 = self.coords[self.tets[:, 2]]
        p3 = self.coords[self.tets[:, 3]]
        centroids = 0.25 * (p0 + p1 + p2 + p3)
        self.tree = cKDTree(centroids)
        self.p0 = p0
        M = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=2)
        self.M_inv = np.linalg.inv(M)
        self.bbox_min = self.coords.min(axis=0)
        self.bbox_max = self.coords.max(axis=0)

    def eval_m(self, pt: np.ndarray, m: np.ndarray) -> np.ndarray | None:
        if np.any(pt < self.bbox_min - 1e-12) or np.any(pt > self.bbox_max + 1e-12):
            return None
        k_near = min(16, len(self.tets))
        _, idxs = self.tree.query(pt, k=k_near)
        if np.isscalar(idxs):
            idxs = np.array([int(idxs)])
        for tid in idxs:
            rel = pt - self.p0[tid]
            lam123 = self.M_inv[tid] @ rel
            lam0 = 1.0 - lam123[0] - lam123[1] - lam123[2]
            if lam0 >= -1e-4 and np.all(lam123 >= -1e-4):
                w = np.array([lam0, lam123[0], lam123[1], lam123[2]])
                vec = w @ m[self.tets[tid]]
                nrm = float(np.linalg.norm(vec))
                return (vec / nrm) if nrm > 1e-12 else None
        return None


def trace_magnetization_streamlines(
    mesh: TetMesh,
    m: np.ndarray,
    n_seeds: int = 16,
    n_steps: int = 55,
    step_frac: float = 0.035,
    interpolator: _TetFieldInterpolator | None = None,
) -> list[dict[str, np.ndarray]]:
    """Trace internal 3D magnetization streamlines `dr/ds = +- m(r)` with exact P1 RK4."""
    m = np.asarray(m, dtype=np.float64)
    interp = interpolator if interpolator is not None else _TetFieldInterpolator(mesh)
    coords = mesh.coords
    span = float(np.max(coords.max(axis=0) - coords.min(axis=0)))
    ds = step_frac * span

    order = np.argsort(coords[:, 2])
    lo = int(0.10 * len(order))
    hi = max(lo + 1, int(0.90 * len(order)))
    pool = order[lo:hi]
    seed_idx = pool[np.linspace(0, len(pool) - 1, min(n_seeds, len(pool)), dtype=int)]

    lines = []
    for s_id in seed_idx:
        p_start = coords[s_id].copy()
        v0 = interp.eval_m(p_start, m)
        if v0 is None:
            continue

        def _march(sign: float) -> tuple[list[np.ndarray], list[float]]:
            pts_m, mz_m = [], []
            p = p_start.copy()
            for _ in range(n_steps):
                k1 = interp.eval_m(p, m)
                if k1 is None:
                    break
                k2 = interp.eval_m(p + 0.5 * sign * ds * k1, m)
                if k2 is None:
                    break
                k3 = interp.eval_m(p + 0.5 * sign * ds * k2, m)
                if k3 is None:
                    break
                k4 = interp.eval_m(p + sign * ds * k3, m)
                if k4 is None:
                    break
                p = p + (sign * ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                v_new = interp.eval_m(p, m)
                if v_new is None:
                    break
                pts_m.append(p.copy())
                mz_m.append(float(v_new[2]))
                if len(pts_m) > 10 and float(np.linalg.norm(p - p_start)) < 1.5 * ds:
                    break
            return pts_m, mz_m

        b_pts, b_mz = _march(-1.0)
        f_pts, f_mz = _march(+1.0)
        full_pts = list(reversed(b_pts)) + [p_start] + f_pts
        full_mz = list(reversed(b_mz)) + [float(v0[2])] + f_mz
        if len(full_pts) >= 4:
            lines.append({
                "points": np.asarray(full_pts, dtype=np.float64),
                "mz": np.asarray(full_mz, dtype=np.float64),
            })
    return lines


def trace_stray_field_lines(
    mesh: TetMesh,
    m: np.ndarray,
    diag: Mapping[str, np.ndarray] | None = None,
    n_seeds: int = 18,
    n_steps: int = 65,
    step_frac: float = 0.055,
    max_radius_factor: float = 2.2,
) -> list[dict[str, np.ndarray]]:
    """Trace mesh-free 3D exterior stray magnetic field lines via exact Coulomb pole integration."""
    m = np.asarray(m, dtype=np.float64)
    if diag is None:
        diag = compute_field_diagnostics(mesh, m)

    coords = mesh.coords
    center = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
    span = float(np.max(coords.max(axis=0) - coords.min(axis=0)))
    r_max = max_radius_factor * span
    ds = step_frac * span

    f_pts = coords[mesh.faces].mean(axis=1)
    f_m = m[mesh.faces].mean(axis=1)
    q_surf = mesh.face_areas * np.sum(f_m * mesh.face_normals, axis=1)

    t_pts = coords[mesh.tets].mean(axis=1)
    div_t = diag["_div_tet"] if "_div_tet" in diag else diag["div_m"][mesh.tets].mean(axis=1)
    q_vol = -mesh.vols * div_t

    src_pts = np.vstack([f_pts, t_pts])
    src_q = np.concatenate([q_surf, q_vol])
    q_tol = 1e-6 * float(np.max(np.abs(src_q))) if len(src_q) > 0 else 0.0
    keep = np.abs(src_q) > q_tol
    if not np.any(keep):
        return []
    src_pts = src_pts[keep]
    src_q = src_q[keep]
    soft2 = (0.015 * span) ** 2

    face_tree = cKDTree(f_pts)
    bbox_min = coords.min(axis=0)
    bbox_max = coords.max(axis=0)

    def _H_stray(pt: np.ndarray) -> np.ndarray:
        diff = pt[None, :] - src_pts
        r2 = np.sum(diff * diff, axis=1) + soft2
        inv_r3 = src_q / (r2 * np.sqrt(r2))
        return np.sum(diff * inv_r3[:, None], axis=0) / (4.0 * np.pi)

    def _is_inside_approx(pt: np.ndarray) -> bool:
        if np.any(pt < bbox_min) or np.any(pt > bbox_max):
            return False
        _, fid = face_tree.query(pt)
        return float(np.dot(pt - f_pts[fid], mesh.face_normals[fid])) < -0.005 * span

    abs_q = np.abs(q_surf)
    cand = np.argsort(abs_q)[::-1]
    selected_fids: list[int] = []
    min_sep = 0.22 * span
    for fid in cand:
        if abs_q[fid] <= 0.0:
            break
        pt_c = f_pts[fid]
        if all(float(np.linalg.norm(pt_c - f_pts[j])) >= min_sep for j in selected_fids):
            selected_fids.append(int(fid))
            if len(selected_fids) >= n_seeds:
                break

    lines = []
    for fid in selected_fids:
        sign = 1.0 if q_surf[fid] >= 0.0 else -1.0
        p = f_pts[fid] + (0.045 * span) * mesh.face_normals[fid]
        pts_l = [p.copy()]
        h0 = _H_stray(p)
        n0 = float(np.linalg.norm(h0))
        if n0 < 1e-30:
            continue
        h_mag_l = [n0]

        for _ in range(n_steps):
            def _dir(x: np.ndarray) -> np.ndarray | None:
                hv = _H_stray(x)
                hn = float(np.linalg.norm(hv))
                return (sign * hv / hn) if hn > 1e-30 else None

            k1 = _dir(p)
            if k1 is None:
                break
            k2 = _dir(p + 0.5 * ds * k1)
            if k2 is None:
                break
            k3 = _dir(p + 0.5 * ds * k2)
            if k3 is None:
                break
            k4 = _dir(p + ds * k3)
            if k4 is None:
                break
            p_next = p + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if float(np.linalg.norm(p_next - center)) > r_max:
                break
            if len(pts_l) > 2 and _is_inside_approx(p_next):
                pts_l.append(p_next.copy())
                h_mag_l.append(float(np.linalg.norm(_H_stray(p_next))))
                break
            p = p_next
            pts_l.append(p.copy())
            h_mag_l.append(float(np.linalg.norm(_H_stray(p))))

        if len(pts_l) >= 4:
            # Always orient points along +H (from N pole to S pole) for consistent arrowheads
            if sign < 0.0:
                pts_l = list(reversed(pts_l))
                h_mag_l = list(reversed(h_mag_l))
            lines.append({
                "points": np.asarray(pts_l, dtype=np.float64),
                "h_mag": np.asarray(h_mag_l, dtype=np.float64),
            })
    return lines


def _fmt_array(arr: np.ndarray, fmt: str = "{:.8g}") -> str:
    flat = np.asarray(arr).ravel()
    if np.issubdtype(flat.dtype, np.integer):
        return " ".join(str(int(v)) for v in flat)
    return " ".join(fmt.format(float(v)) for v in flat)


def export_vtu(
    mesh: TetMesh,
    m: np.ndarray,
    path: str | Path,
    scalars: Mapping[str, np.ndarray] | None = None,
    vectors: Mapping[str, np.ndarray] | None = None,
    scale: float = 1.0,
    include_diagnostics: bool = True,
) -> Path:
    """Export a tetrahedral mesh, magnetization, and differential diagnostics to ParaView XML (.vtu)."""
    m = np.asarray(m, dtype=np.float64)
    if m.shape != (mesh.n_nodes, 3):
        raise ValueError(f"Expected m of shape {(mesh.n_nodes, 3)}, got {m.shape}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    coords = np.asarray(mesh.coords, dtype=np.float64) * float(scale)
    tets = np.asarray(mesh.tets, dtype=np.int32)
    n_pts = mesh.n_nodes
    n_cells = mesh.n_tets

    offsets = np.arange(4, 4 * n_cells + 1, 4, dtype=np.int32)
    cell_types = np.full(n_cells, 10, dtype=np.uint8)
    phi_xy = np.arctan2(m[:, 1], m[:, 0])
    m_core = np.abs(m[:, 2])

    all_scalars: dict[str, np.ndarray] = {"mz": m[:, 2], "phi_xy": phi_xy, "abs_mz": m_core}
    all_vectors: dict[str, np.ndarray] = {"m": m}

    if include_diagnostics:
        diag = compute_field_diagnostics(mesh, m)
        all_scalars["div_m"] = diag["div_m"]
        all_scalars["vol_charge"] = diag["vol_charge"]
        all_scalars["curl_mag"] = diag["curl_mag"]
        all_scalars["helicity"] = diag["helicity"]
        all_scalars["grad_sq"] = diag["grad_sq"]
        all_scalars["topo_density"] = diag["topo_density"]
        all_vectors["curl_m"] = diag["curl_m"]
        all_vectors["emergent_B"] = diag["emergent_B"]

    if scalars:
        for name, arr in scalars.items():
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != (n_pts,):
                raise ValueError(f"Scalar field {name!r} must have shape {(n_pts,)}, got {a.shape}")
            all_scalars[str(name)] = a

    if vectors:
        for name, arr in vectors.items():
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != (n_pts, 3):
                raise ValueError(f"Vector field {name!r} must have shape {(n_pts, 3)}, got {a.shape}")
            all_vectors[str(name)] = a

    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
        '  <UnstructuredGrid>',
        f'    <Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">',
        '      <PointData Vectors="m" Scalars="mz">',
    ]
    for name, arr in all_vectors.items():
        safe = html.escape(name, quote=True)
        lines.extend([
            f'        <DataArray type="Float64" Name="{safe}" NumberOfComponents="3" format="ascii">',
            f'          {_fmt_array(arr)}',
            '        </DataArray>',
        ])
    for name, arr in all_scalars.items():
        safe = html.escape(name, quote=True)
        lines.extend([
            f'        <DataArray type="Float64" Name="{safe}" NumberOfComponents="1" format="ascii">',
            f'          {_fmt_array(arr)}',
            '        </DataArray>',
        ])
    lines.extend([
        '      </PointData>',
        '      <CellData Scalars="subdomain">',
        '        <DataArray type="Int32" Name="subdomain" NumberOfComponents="1" format="ascii">',
        f'          {_fmt_array(np.asarray(mesh.subdomains, dtype=np.int32))}',
        '        </DataArray>',
        '        <DataArray type="Float64" Name="volume" NumberOfComponents="1" format="ascii">',
        f'          {_fmt_array(np.asarray(mesh.vols, dtype=np.float64))}',
        '        </DataArray>',
        '      </CellData>',
        '      <Points>',
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
        f'          {_fmt_array(coords)}',
        '        </DataArray>',
        '      </Points>',
        '      <Cells>',
        '        <DataArray type="Int32" Name="connectivity" format="ascii">',
        f'          {_fmt_array(tets)}',
        '        </DataArray>',
        '        <DataArray type="Int32" Name="offsets" format="ascii">',
        f'          {_fmt_array(offsets)}',
        '        </DataArray>',
        '        <DataArray type="UInt8" Name="types" format="ascii">',
        f'          {_fmt_array(cell_types)}',
        '        </DataArray>',
        '      </Cells>',
        '    </Piece>',
        '  </UnstructuredGrid>',
        '</VTKFile>',
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_vtu_series(
    mesh: TetMesh,
    frames: Sequence[np.ndarray] | np.ndarray,
    out_dir: str | Path,
    prefix: str = "frame",
    times: Sequence[float] | None = None,
    scale: float = 1.0,
    include_diagnostics: bool = True,
) -> Path:
    """Export a sequence of magnetization states (CI-GNEB path or LLG trajectory) as `.vtu` + `.pvd`."""
    frame_arr = [np.asarray(f, dtype=np.float64) for f in frames]
    if len(frame_arr) == 0:
        raise ValueError("frames must be non-empty.")
    if times is None:
        times = [float(i) for i in range(len(frame_arr))]
    if len(times) != len(frame_arr):
        raise ValueError(f"len(times)={len(times)} does not match len(frames)={len(frame_arr)}.")

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    pvd_lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        '  <Collection>',
    ]
    for idx, (m_f, t_val) in enumerate(zip(frame_arr, times)):
        fname = f"{prefix}_{idx:04d}.vtu"
        export_vtu(mesh, m_f, out_dir_p / fname, scale=scale, include_diagnostics=include_diagnostics)
        pvd_lines.append(f'    <DataSet timestep="{float(t_val):.12g}" group="" part="0" file="{fname}"/>')
    pvd_lines.extend(['  </Collection>', '</VTKFile>'])
    pvd_path = out_dir_p / f"{prefix}.pvd"
    pvd_path.write_text("\n".join(pvd_lines) + "\n", encoding="utf-8")
    return pvd_path


def _normalize_frames(m_or_frames: np.ndarray | Sequence[np.ndarray], n_nodes: int) -> list[np.ndarray]:
    arr = np.asarray(m_or_frames, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape != (n_nodes, 3):
            raise ValueError(f"Expected m of shape {(n_nodes, 3)}, got {arr.shape}")
        return [arr]
    if arr.ndim == 3:
        if arr.shape[1:] != (n_nodes, 3):
            raise ValueError(f"Expected frames of shape (T, {n_nodes}, 3), got {arr.shape}")
        return [arr[i] for i in range(arr.shape[0])]
    raise ValueError(f"Expected 2D (N, 3) or 3D (T, N, 3) magnetization array, got ndim={arr.ndim}")


def _nice_scale_bar_nm(span_nm: float) -> float:
    target = max(span_nm * 0.30, 1e-3)
    exp = 10.0 ** np.floor(np.log10(target))
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if mult * exp >= target:
            return float(mult * exp)
    return float(10.0 * exp)


def export_html(
    mesh: TetMesh,
    m_or_frames: np.ndarray | Sequence[np.ndarray],
    path: str | Path,
    title: str = "FerroFEM 3D Micromagnetic Studio",
    max_arrows: int = 2500,
    frame_labels: Sequence[str] | None = None,
    theme: str = "dark",
    default_color: str = "mz",
    include_core: bool = True,
    include_m_streamlines: bool = True,
    include_stray_lines: bool = True,
    include_imaging: bool = True,
    n_streamlines: int = 16,
    n_stray_lines: int = 16,
    imaging_grid: int = 36,
) -> Path:
    """Export a comprehensive 3-tab (3D View | Topology | Imaging Lab) interactive HTML studio.

    Integrates:
    - Magnetism: 3-axis (X/Y/Z) real-time cutaway cap, surface/volume charges, internal M-streamlines,
      exterior Coulomb H-stray field lines with N->S arrowheads.
    - Topology: Curved 3D vortex core filament, Bloch-point markers, live S^2 Bloch-sphere spin map,
      and axial Q(z) & m_z^core(z) topological profile synced with the Cut slider.
    - Imaging: Synthetic MFM (dHz/dz), synthetic Off-Axis Electron Holography / LTEM (projected
      induction + Aharonov-Bohm phase fringes), and live 2D cross-section vector map.
    """
    frames = _normalize_frames(m_or_frames, mesh.n_nodes)
    n_frames = len(frames)
    if frame_labels is None:
        labels = [f"State {i + 1} / {n_frames}" for i in range(n_frames)]
    else:
        labels = [str(x) for x in frame_labels]
        if len(labels) != n_frames:
            raise ValueError(f"len(frame_labels)={len(labels)} != n_frames={n_frames}")

    valid_colors = ("hsl", "mz", "mx", "my", "core", "curl", "helicity", "charge", "exchange", "topo")
    if theme not in ("dark", "light"):
        raise ValueError(f"theme must be 'dark' or 'light', got {theme!r}")
    if default_color not in valid_colors:
        raise ValueError(f"default_color must be one of {valid_colors}, got {default_color!r}")

    coords = np.asarray(mesh.coords, dtype=np.float64)
    c_min = coords.min(axis=0)
    c_max = coords.max(axis=0)
    center = 0.5 * (c_min + c_max)
    span = float(np.max(c_max - c_min))
    scale = 2.0 / span if span > 0 else 1.0
    c_norm = (coords - center[None, :]) * scale

    b_ids = np.asarray(mesh.bnode_ids, dtype=np.int64)
    surf_verts = np.round(c_norm[b_ids], 5).ravel().tolist()
    surf_tris = np.asarray(mesh.face_bidx, dtype=np.int32).ravel().tolist()
    all_node_pos = np.round(c_norm, 5).ravel().tolist()
    all_tets = np.asarray(mesh.tets, dtype=np.int32).ravel().tolist()

    if mesh.n_nodes > max_arrows:
        step = max(1, mesh.n_nodes // max_arrows)
        arrow_idx = np.arange(0, mesh.n_nodes, step, dtype=np.int64)[:max_arrows]
    else:
        arrow_idx = np.arange(mesh.n_nodes, dtype=np.int64)

    bounds = [[round(float(c_norm[:, ax].min()), 4), round(float(c_norm[:, ax].max()), 4)] for ax in range(3)]
    vols = np.asarray(mesh.node_vols, dtype=np.float64)
    v_tot = float(np.sum(vols)) if float(np.sum(vols)) > 0 else 1.0
    grad_phi = _tet_grad_phi(mesh)
    interp = _TetFieldInterpolator(mesh) if include_m_streamlines else None

    frame_vecs_all, frame_means, frame_stats = [], [], []
    diag_curl, diag_hel, diag_chg, diag_ex, diag_topo = [], [], [], [], []
    core_frames, m_stream_frames, stray_frames, imaging_frames = [], [], [], []

    for f in frames:
        frame_vecs_all.append(np.round(f, 4).ravel().tolist())
        m_mean = np.sum(vols[:, None] * f, axis=0) / v_tot
        m_norm = float(np.linalg.norm(m_mean))
        frame_means.append([round(float(x), 4) for x in m_mean])

        d = compute_field_diagnostics(mesh, f, grad_phi=grad_phi)
        curl_nm = d["curl_mag"] * 1e-9
        hel_nm = d["helicity"] * 1e-9
        chg_nm = d["vol_charge"] * 1e-9
        ex_nm2 = d["grad_sq"] * 1e-18
        topo_nm2 = d["topo_density"] * 1e-18

        diag_curl.append(np.round(curl_nm, 4).tolist())
        diag_hel.append(np.round(hel_nm, 4).tolist())
        diag_chg.append(np.round(chg_nm, 4).tolist())
        diag_ex.append(np.round(ex_nm2, 5).tolist())
        diag_topo.append(np.round(topo_nm2, 5).tolist())

        if include_core:
            core = extract_vortex_core(mesh, f, diag=d, n_slices=24, axis=2)
            c_pts_n = (core["points"] - center[None, :]) * scale if len(core["points"]) > 0 else np.zeros((0, 3))
            bp_n = (core["bloch_points"] - center[None, :]) * scale if len(core["bloch_points"]) > 0 else np.zeros((0, 3))
            n_bp = len(core["bloch_points"])
            q_mid = float(np.median(core["q_profile"])) if len(core["q_profile"]) > 0 else 0.0
            core_frames.append({
                "pts": np.round(c_pts_n, 4).ravel().tolist(),
                "mz": np.round(core["mz"], 3).tolist(),
                "q": np.round(core["q_profile"], 3).tolist(),
                "zf": np.round(core["z_fracs"], 3).tolist(),
                "bps": np.round(bp_n, 4).ravel().tolist(),
            })
        else:
            n_bp, q_mid = 0, 0.0
            core_frames.append({"pts": [], "mz": [], "q": [], "zf": [], "bps": []})

        if m_norm > 0.85:
            domain_cls = "Single-Domain (SD)"
        elif n_bp > 0:
            domain_cls = f"Bloch-Point Vortex ({n_bp} BP)"
        elif m_norm < 0.35:
            domain_cls = "Flux-Closed Vortex"
        else:
            domain_cls = "Flower / Canted"

        frame_stats.append({
            "domain_cls": domain_cls,
            "mean_hel": round(float(np.sum(vols * hel_nm) / v_tot), 4),
            "rms_curl": round(float(np.sqrt(np.sum(vols * curl_nm ** 2) / v_tot)), 4),
            "rms_chg": round(float(np.sqrt(np.sum(vols * chg_nm ** 2) / v_tot)), 4),
            "max_ex": round(float(np.max(ex_nm2)), 4),
            "max_topo": round(float(np.max(topo_nm2)), 4),
            "q_mid": round(q_mid, 3),
            "n_bp": int(n_bp),
        })

        if include_m_streamlines:
            sls = trace_magnetization_streamlines(mesh, f, n_seeds=n_streamlines, interpolator=interp)
            m_stream_frames.append([
                {
                    "pts": np.round((sl["points"] - center[None, :]) * scale, 4).ravel().tolist(),
                    "mz": np.round(sl["mz"], 3).tolist(),
                }
                for sl in sls
            ])
        else:
            m_stream_frames.append([])

        if include_stray_lines:
            h_sls = trace_stray_field_lines(mesh, f, diag=d, n_seeds=n_stray_lines)
            stray_frames.append([
                {"pts": np.round((sl["points"] - center[None, :]) * scale, 4).ravel().tolist()}
                for sl in h_sls
            ])
        else:
            stray_frames.append([])

        if include_imaging:
            img = compute_imaging_maps(mesh, f, diag=d, grid_n=imaging_grid)
            mfm = img["mfm_dHz_dz"]
            mfm_cap = float(max(np.max(np.abs(mfm)), 1e-30))
            holo = img["holo_phase"]
            holo_cap = float(max(np.max(np.abs(holo)), 1e-30))
            pmx, pmy = img["proj_mx"], img["proj_my"]
            p_cap = float(max(np.max(np.hypot(pmx, pmy)), 1e-30))
            imaging_frames.append({
                "n": int(imaging_grid),
                "mfm": np.round(mfm / mfm_cap, 3).ravel().tolist(),
                "holo": np.round(holo / holo_cap, 3).ravel().tolist(),
                "pmx": np.round(pmx / p_cap, 3).ravel().tolist(),
                "pmy": np.round(pmy / p_cap, 3).ravel().tolist(),
            })
        else:
            imaging_frames.append(None)

    def _pos_cap(series: list[list[float]], floor: float = 1e-4) -> float:
        vals = np.concatenate([np.asarray(s, dtype=np.float64) for s in series])
        return round(float(max(np.percentile(vals, 98), floor)), 5)

    def _sym_cap(series: list[list[float]], floor: float = 1e-4) -> float:
        vals = np.abs(np.concatenate([np.asarray(s, dtype=np.float64) for s in series]))
        return round(float(max(np.percentile(vals, 98), floor)), 5)

    diag_caps = {
        "curl": _pos_cap(diag_curl),
        "helicity": _sym_cap(diag_hel),
        "charge": _sym_cap(diag_chg),
        "exchange": _pos_cap(diag_ex),
        "topo": _pos_cap(diag_topo),
    }

    span_nm = span * 1e9
    sbar_nm = _nice_scale_bar_nm(span_nm)
    sbar_world = (sbar_nm / span_nm) * 2.0 if span_nm > 0 else 0.5
    default_arrow_len = float(np.clip(1.45 / max(len(arrow_idx) ** (1.0 / 3.0), 2.0), 0.055, 0.30))

    payload = {
        "title": title,
        "theme": theme,
        "default_color": default_color,
        "n_nodes": int(mesh.n_nodes),
        "n_tets": int(mesh.n_tets),
        "n_arrows": int(len(arrow_idx)),
        "span_nm": round(span_nm, 2),
        "sbar_nm": round(sbar_nm, 2),
        "sbar_world": round(float(sbar_world), 4),
        "bounds": bounds,
        "default_arrow_len": round(default_arrow_len, 4),
        "b_ids": b_ids.tolist(),
        "surf_verts": surf_verts,
        "surf_tris": surf_tris,
        "node_pos": all_node_pos,
        "tets": all_tets,
        "arrow_idx": arrow_idx.tolist(),
        "frames": frame_vecs_all,
        "means": frame_means,
        "stats": frame_stats,
        "labels": labels,
        "diag": {
            "curl": diag_curl,
            "helicity": diag_hel,
            "charge": diag_chg,
            "exchange": diag_ex,
            "topo": diag_topo,
        },
        "caps": diag_caps,
        "cores": core_frames,
        "m_streams": m_stream_frames,
        "stray_lines": stray_frames,
        "imaging": imaging_frames,
    }

    safe_title = html.escape(title)
    payload_json = json.dumps(payload, separators=(",", ":"))

    html_doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="{theme}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #090e1a;
    --panel: rgba(13, 20, 36, 0.86);
    --panel-border: rgba(148, 163, 184, 0.22);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ctrl-bg: rgba(30, 41, 59, 0.88);
    --ctrl-hover: rgba(51, 65, 85, 0.96);
    --ctrl-border: rgba(148, 163, 184, 0.28);
    --mono: #7dd3fc;
    --canvas-bg: #0f172a;
    --shadow: 0 12px 32px rgba(0, 0, 0, 0.42);
  }}
  [data-theme="light"] {{
    --bg: #ffffff;
    --panel: rgba(255, 255, 255, 0.92);
    --panel-border: rgba(15, 23, 42, 0.12);
    --text: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --ctrl-bg: rgba(241, 245, 249, 0.96);
    --ctrl-hover: rgba(226, 232, 240, 1.0);
    --ctrl-border: rgba(15, 23, 42, 0.16);
    --mono: #0369a1;
    --canvas-bg: #f8fafc;
    --shadow: 0 10px 28px rgba(15, 23, 42, 0.10);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg); color: var(--text);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow: hidden; -webkit-font-smoothing: antialiased;
  }}
  #canvas-wrap {{ width: 100vw; height: 100vh; position: relative; }}
  .glass {{
    background: var(--panel); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--panel-border); border-radius: 12px; box-shadow: var(--shadow);
  }}
  #hud {{
    position: absolute; top: 14px; left: 14px; width: 334px; max-height: calc(100vh - 76px);
    overflow-y: auto; padding: 13px 15px; font-size: 12px; line-height: 1.44; z-index: 10;
    transition: opacity 0.2s ease, transform 0.2s ease;
  }}
  #hud.hidden {{ opacity: 0; pointer-events: none; transform: translateX(-12px); }}
  .hud-head {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; margin-bottom: 3px; }}
  #hud h1 {{ font-size: 13.6px; font-weight: 650; letter-spacing: -0.01em; color: var(--text); }}
  .badge {{
    font-size: 9.6px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;
    color: var(--accent); border: 1px solid var(--panel-border); border-radius: 999px;
    padding: 1px 7px; white-space: nowrap;
  }}
  .meta {{ color: var(--muted); font-size: 10.8px; margin-bottom: 8px; font-variant-numeric: tabular-nums; }}
  .tabs {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; margin-bottom: 10px; }}
  .tab-btn {{
    padding: 5px 4px; font-size: 11.2px; font-weight: 600; border-radius: 8px;
    background: var(--ctrl-bg); color: var(--muted); border: 1px solid transparent; cursor: pointer;
  }}
  .tab-btn.active {{
    color: var(--text); border-color: var(--accent); background: var(--ctrl-hover);
  }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .section {{ margin-top: 9px; padding-top: 9px; border-top: 1px solid var(--panel-border); }}
  .sec-title {{ font-size: 10.4px; color: var(--muted); font-weight: 650; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; }}
  .row {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-top: 6px; }}
  .row label {{ color: var(--muted); font-size: 11.3px; white-space: nowrap; min-width: 56px; }}
  .val-tag {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px;
    color: var(--muted); min-width: 36px; text-align: right; font-variant-numeric: tabular-nums;
  }}
  input[type="range"] {{ flex: 1; accent-color: var(--accent); cursor: pointer; height: 4px; }}
  select, button {{
    background: var(--ctrl-bg); color: var(--text); border: 1px solid var(--ctrl-border);
    border-radius: 7px; padding: 4px 8px; font-size: 11.2px; font-weight: 500;
    cursor: pointer; transition: background 0.15s ease;
  }}
  select {{ flex: 1; }}
  button:hover, select:hover {{ background: var(--ctrl-hover); }}
  .axis-grp {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; flex: 1; }}
  .axis-btn.active {{ border-color: var(--accent); color: var(--accent); font-weight: 700; }}
  .chk-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5px 8px; margin-top: 5px; }}
  .chk-item {{ display: flex; align-items: center; gap: 6px; font-size: 11.2px; color: var(--text); cursor: pointer; }}
  .chk-item input {{ accent-color: var(--accent); cursor: pointer; }}
  .btn-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; margin-top: 5px; }}
  .btn-grid button {{ padding: 4px 2px; font-size: 10.8px; text-align: center; }}
  .action-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 7px; }}
  .card {{
    background: var(--canvas-bg); border: 1px solid var(--panel-border);
    border-radius: 9px; padding: 8px; margin-top: 7px;
  }}
  .card-head {{ display: flex; justify-content: space-between; font-size: 10.6px; color: var(--muted); margin-bottom: 5px; font-weight: 600; }}
  .viz-canvas {{ width: 100%; height: auto; display: block; border-radius: 6px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }}
  .kv-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-top: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.6px; font-variant-numeric: tabular-nums;
  }}
  .kv {{ background: var(--canvas-bg); border: 1px solid var(--panel-border); border-radius: 7px; padding: 5px 7px; }}
  .kv .k {{ color: var(--muted); font-size: 9.8px; display: block; }}
  .kv .v {{ color: var(--mono); font-weight: 600; }}
  #hud-toggle {{
    position: absolute; top: 14px; right: 14px; z-index: 12;
    padding: 6px 11px; font-size: 11.5px; border-radius: 999px;
  }}
  #legend {{
    position: absolute; bottom: 16px; right: 16px; padding: 10px 12px;
    font-size: 11px; min-width: 196px; z-index: 10;
  }}
  .leg-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 5px; font-weight: 600; }}
  .cbar-grad {{ width: 100%; height: 10px; border-radius: 5px; margin: 4px 0; }}
  .cbar-ticks {{ display: flex; justify-content: space-between; color: var(--muted); font-variant-numeric: tabular-nums; font-size: 10.5px; }}
  #scalebar {{
    position: absolute; bottom: 16px; left: 14px; padding: 8px 12px;
    font-size: 11px; z-index: 10; display: flex; align-items: center; gap: 10px;
    font-variant-numeric: tabular-nums;
  }}
  .sbar-line {{ width: 56px; height: 3px; border-radius: 2px; background: var(--text); }}
  .hint {{ color: var(--muted); font-size: 10px; margin-top: 7px; }}
  #fallback {{ display: none; position: absolute; inset: 0; align-items: center; justify-content: center; padding: 24px; text-align: center; }}
</style>
</head>
<body>
<div id="canvas-wrap">
  <button id="hud-toggle" class="glass" title="Toggle HUD (H)">Hide UI</button>

  <div id="hud" class="glass">
    <div class="hud-head">
      <h1 id="title-el">{safe_title}</h1>
      <span class="badge" id="domain-badge">FerroFEM</span>
    </div>
    <div class="meta" id="meta-el"></div>

    <div class="tabs">
      <button class="tab-btn active" data-tab="view">3D View</button>
      <button class="tab-btn" data-tab="topo">Topology</button>
      <button class="tab-btn" data-tab="img">Imaging</button>
    </div>

    <!-- TAB 1: 3D MAGNETISM & CUTAWAY -->
    <div class="tab-pane active" id="pane-view">
      <div class="row" style="margin-top:0;">
        <label for="color-mode">Field</label>
        <select id="color-mode">
          <optgroup label="Magnetization">
            <option value="mz">m_z (RdBu Diverging)</option>
            <option value="mx">m_x (RdBu Diverging)</option>
            <option value="my">m_y (RdBu Diverging)</option>
            <option value="hsl">3D Spin Sphere (HSL)</option>
            <option value="core">Vortex Core |m_z| (Magma)</option>
          </optgroup>
          <optgroup label="Differential &amp; Topology">
            <option value="curl">|∇×m| Vorticity (Magma)</option>
            <option value="helicity">m·(∇×m) Helicity (RdBu)</option>
            <option value="charge">−∇·m Vol. Charge (RdBu)</option>
            <option value="exchange">|∇m|² Exchange (Viridis)</option>
            <option value="topo">|Ω| Topological Density (Magma)</option>
          </optgroup>
        </select>
      </div>

      <div class="section">
        <div class="sec-title">3-Axis Cross-Section &amp; Slicing</div>
        <div class="row">
          <label>Cut Axis</label>
          <div class="axis-grp">
            <button class="axis-btn" data-axis="0">X</button>
            <button class="axis-btn" data-axis="1">Y</button>
            <button class="axis-btn active" data-axis="2">Z</button>
          </div>
        </div>
        <div class="row">
          <label for="slice-sl" id="slice-lbl">Z-Cut</label>
          <input id="slice-sl" type="range" min="0.06" max="1.0" step="0.01" value="0.50" />
          <span class="val-tag" id="slice-val">50%</span>
        </div>
        <div class="row">
          <label for="arrow-mode">Arrows</label>
          <select id="arrow-mode">
            <option value="slab">Thin Slab at Cut</option>
            <option value="below">Below Cut</option>
            <option value="volume">Full Volume</option>
            <option value="none">Hidden (Cutaway Only)</option>
          </select>
        </div>
        <div class="row">
          <label for="iso-sl">Iso-Cut</label>
          <input id="iso-sl" type="range" min="0" max="0.92" step="0.02" value="0" />
          <span class="val-tag" id="iso-val">0%</span>
        </div>
        <div class="row">
          <label for="scale-sl">Glyphs</label>
          <input id="scale-sl" type="range" min="0.45" max="2.2" step="0.05" value="1.05" />
          <span class="val-tag" id="scale-val">1.05</span>
        </div>
      </div>

      <div class="section">
        <div class="sec-title">3D Overlays &amp; Field Lines</div>
        <div class="chk-grid">
          <label class="chk-item"><input type="checkbox" id="chk-cap" checked /> Cutaway Cap</label>
          <label class="chk-item"><input type="checkbox" id="chk-core" checked /> Vortex Core</label>
          <label class="chk-item"><input type="checkbox" id="chk-mstream" /> M-Streamlines</label>
          <label class="chk-item"><input type="checkbox" id="chk-stray" /> H-Stray Lines</label>
        </div>
      </div>

      <div class="section">
        <div class="sec-title">Camera &amp; Export</div>
        <div class="btn-grid">
          <button data-cam="iso">Iso</button>
          <button data-cam="111">[111]</button>
          <button data-cam="xy">XY</button>
          <button data-cam="xz">XZ</button>
          <button data-cam="yz">YZ</button>
        </div>
        <div class="action-row">
          <button id="theme-btn" title="Switch Theme (L)">Light Theme</button>
          <button id="png-btn" title="Export 2x Publication PNG">Save 2× PNG</button>
        </div>
      </div>
    </div>

    <!-- TAB 2: TOPOLOGY -->
    <div class="tab-pane" id="pane-topo">
      <div class="kv-grid" id="topo-kv"></div>
      <div class="card">
        <div class="card-head"><span>S² Bloch Sphere Distribution</span><span>Order Parameter</span></div>
        <canvas id="s2-canvas" class="viz-canvas" width="280" height="150"></canvas>
      </div>
      <div class="card">
        <div class="card-head"><span>Axial Core Polarity m_z(z) &amp; Q(z)</span><span>Synced to Cut</span></div>
        <canvas id="profile-canvas" class="viz-canvas" width="280" height="118"></canvas>
      </div>
    </div>

    <!-- TAB 3: IMAGING LAB -->
    <div class="tab-pane" id="pane-img">
      <div class="two-col">
        <div class="card" style="margin-top:0;">
          <div class="card-head"><span>MFM</span><span>∂Hz/∂z</span></div>
          <canvas id="mfm-canvas" class="viz-canvas" width="132" height="132"></canvas>
        </div>
        <div class="card" style="margin-top:0;">
          <div class="card-head"><span>Holography</span><span>cos Φ_mag</span></div>
          <canvas id="holo-canvas" class="viz-canvas" width="132" height="132"></canvas>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><span id="slice2d-title">Live 2D Cross-Section Vectors</span><span>Synced to Cut</span></div>
        <canvas id="slice2d-canvas" class="viz-canvas" width="280" height="190"></canvas>
      </div>
      <div class="action-row" style="margin-top:7px;">
        <button id="save-img-btn" style="grid-column:span 2;">Save Imaging Panel PNG</button>
      </div>
    </div>

    <div id="anim-controls" class="section" style="display:none;">
      <div class="row" style="margin-top:0;">
        <button id="play-btn" style="min-width:56px;">Play</button>
        <input id="frame-sl" type="range" min="0" max="0" step="1" value="0" />
      </div>
      <div class="meta" id="frame-label" style="margin-top:5px;margin-bottom:0;color:var(--text);"></div>
    </div>

    <div class="hint">Keys: <b>1/2/3</b> tabs · <b>H</b> hide UI · <b>L</b> theme · <b>Space</b> play</div>
  </div>

  <div id="scalebar" class="glass">
    <div class="sbar-line"></div>
    <span id="sbar-label"></span>
  </div>

  <div id="legend" class="glass">
    <div class="leg-head"><span id="cbar-title">m_z</span><span style="color:var(--muted);font-weight:400;" id="cbar-sub">RdBu</span></div>
    <div class="cbar-grad" id="cbar-grad"></div>
    <div class="cbar-ticks"><span id="cbar-min">-1.0</span><span id="cbar-mid">0.0</span><span id="cbar-max">+1.0</span></div>
  </div>

  <div id="fallback"><div>Three.js CDN could not be loaded (offline environment). Full mesh, diagnostics, topology &amp; microscopy JSON is embedded in <code>#ferrofem-data</code>.</div></div>
</div>

<script id="ferrofem-data" type="application/json">{payload_json}</script>
<script type="importmap">
{{
  "imports": {{
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
  }}
}}
</script>
<script type="module">
const DATA = JSON.parse(document.getElementById("ferrofem-data").textContent);
document.getElementById("meta-el").textContent =
  `${{DATA.n_nodes.toLocaleString()}} nodes · ${{DATA.n_tets.toLocaleString()}} tets · span ${{DATA.span_nm}} nm`;
document.getElementById("sbar-label").textContent = `Ref scale: ${{DATA.sbar_nm}} nm (grain ${{DATA.span_nm}} nm)`;
document.getElementById("color-mode").value = DATA.default_color;

let THREE, OrbitControls;
try {{
  THREE = await import("three");
  ({{ OrbitControls }} = await import("three/addons/controls/OrbitControls.js"));
}} catch (err) {{
  document.getElementById("fallback").style.display = "flex";
  throw err;
}}

const wrap = document.getElementById("canvas-wrap");
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.01, 100);
camera.position.set(2.35, 1.85, 2.55);

const renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.localClippingEnabled = true;
wrap.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;

const hemi = new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 0.90);
scene.add(hemi);
const keyLight = new THREE.DirectionalLight(0xffffff, 1.12);
keyLight.position.set(4.5, 6.0, 5.5);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.48);
rimLight.position.set(-4.5, -2.5, -4.5);
scene.add(rimLight);

const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 10.0);

const ghostGeo = new THREE.BufferGeometry();
ghostGeo.setAttribute("position", new THREE.Float32BufferAttribute(DATA.surf_verts, 3));
ghostGeo.setIndex(DATA.surf_tris);
ghostGeo.computeVertexNormals();
const ghostMat = new THREE.MeshPhysicalMaterial({{
  color: 0x94a3b8, roughness: 0.35, metalness: 0.02,
  transparent: true, opacity: 0.11, side: THREE.DoubleSide, depthWrite: false
}});
scene.add(new THREE.Mesh(ghostGeo, ghostMat));

const edgeGeo = new THREE.EdgesGeometry(ghostGeo, 22);
const edgeMat = new THREE.LineBasicMaterial({{ color: 0x64748b, transparent: true, opacity: 0.25 }});
scene.add(new THREE.LineSegments(edgeGeo, edgeMat));

const solidShellGeo = ghostGeo.clone();
const surfColors = new Float32Array(DATA.b_ids.length * 3);
solidShellGeo.setAttribute("color", new THREE.BufferAttribute(surfColors, 3));
const solidShellMat = new THREE.MeshStandardMaterial({{
  vertexColors: true, roughness: 0.48, metalness: 0.06,
  side: THREE.DoubleSide, clippingPlanes: [clipPlane]
}});
const solidShellMesh = new THREE.Mesh(solidShellGeo, solidShellMat);
scene.add(solidShellMesh);

const capGeo = new THREE.BufferGeometry();
const capMat = new THREE.MeshStandardMaterial({{
  vertexColors: true, roughness: 0.42, metalness: 0.04, side: THREE.DoubleSide
}});
const capMesh = new THREE.Mesh(capGeo, capMat);
scene.add(capMesh);

const triad = new THREE.AxesHelper(0.32);
triad.position.set(-1.32, -1.18, -1.18);
scene.add(triad);

const sbarGeo = new THREE.CylinderGeometry(0.012, 0.012, DATA.sbar_world, 12);
sbarGeo.rotateZ(Math.PI / 2);
const sbarMat = new THREE.MeshBasicMaterial({{ color: 0x94a3b8 }});
const sbarMesh = new THREE.Mesh(sbarGeo, sbarMat);
sbarMesh.position.set(-1.32 + 0.5 * DATA.sbar_world, -1.26, -1.18);
scene.add(sbarMesh);

const nArr = DATA.n_arrows;
const shaftGeo = new THREE.CylinderGeometry(0.068, 0.068, 0.58, 10);
shaftGeo.translate(0, -0.15, 0);
const headGeo = new THREE.ConeGeometry(0.185, 0.48, 12);
headGeo.translate(0, 0.34, 0);
const glyphMat = new THREE.MeshStandardMaterial({{ color: 0xffffff, roughness: 0.34, metalness: 0.12 }});
const shafts = new THREE.InstancedMesh(shaftGeo, glyphMat, nArr);
const heads = new THREE.InstancedMesh(headGeo, glyphMat, nArr);
shafts.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
heads.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
scene.add(shafts);
scene.add(heads);

const coreGroup = new THREE.Group();
const mStreamGroup = new THREE.Group();
const strayGroup = new THREE.Group();
mStreamGroup.visible = false;
strayGroup.visible = false;
scene.add(coreGroup);
scene.add(mStreamGroup);
scene.add(strayGroup);

const RDBU = [
  [0.020, 0.188, 0.380], [0.129, 0.400, 0.675], [0.263, 0.576, 0.765],
  [0.573, 0.773, 0.871], [0.820, 0.898, 0.941], [0.969, 0.969, 0.969],
  [0.992, 0.859, 0.780], [0.957, 0.647, 0.510], [0.839, 0.376, 0.302],
  [0.698, 0.094, 0.169], [0.404, 0.000, 0.122]
];
const MAGMA = [
  [0.070, 0.055, 0.210], [0.232, 0.059, 0.435], [0.447, 0.122, 0.506],
  [0.667, 0.196, 0.490], [0.863, 0.294, 0.412], [0.969, 0.467, 0.361],
  [0.996, 0.710, 0.482], [0.988, 0.960, 0.749]
];
const VIRIDIS = [
  [0.267, 0.005, 0.329], [0.283, 0.141, 0.458], [0.254, 0.265, 0.530],
  [0.207, 0.372, 0.553], [0.164, 0.471, 0.558], [0.128, 0.567, 0.551],
  [0.267, 0.679, 0.480], [0.556, 0.795, 0.321], [0.993, 0.906, 0.144]
];

const dummy = new THREE.Object3D();
const up = new THREE.Vector3(0, 1, 0);
const dir = new THREE.Vector3();
const col = new THREE.Color();

function sampleLUT(lut, u, targetCol = col) {{
  const x = Math.max(0, Math.min(1, u)) * (lut.length - 1);
  const i0 = Math.floor(x), i1 = Math.min(lut.length - 1, i0 + 1), f = x - i0;
  targetCol.setRGB(
    lut[i0][0] + f * (lut[i1][0] - lut[i0][0]),
    lut[i0][1] + f * (lut[i1][1] - lut[i0][1]),
    lut[i0][2] + f * (lut[i1][2] - lut[i0][2])
  );
  return targetCol;
}}

function spinSphereHSL(mx, my, mz, targetCol = col) {{
  const hue = (Math.atan2(my, mx) / (2 * Math.PI) + 1.0) % 1.0;
  targetCol.setHSL(hue, 0.82, 0.50 + 0.36 * Math.max(-1, Math.min(1, mz)));
  return targetCol;
}}

let currentFrame = 0;
let cutAxis = 2; // 0=X, 1=Y, 2=Z
let arrowScale = 1.05;
let sliceFrac = 0.50;
let isoCut = 0.0;
let arrowMode = "slab";
let showCap = true;
let colorMode = DATA.default_color;
let currentTheme = DATA.theme;

function nodeColor(nodeIdx, idx, outCol = col) {{
  const vecs = DATA.frames[idx];
  const mx = vecs[3 * nodeIdx], my = vecs[3 * nodeIdx + 1], mz = vecs[3 * nodeIdx + 2];
  if (colorMode === "hsl") return spinSphereHSL(mx, my, mz, outCol);
  if (colorMode === "mz") return sampleLUT(RDBU, 0.5 * (mz + 1), outCol);
  if (colorMode === "mx") return sampleLUT(RDBU, 0.5 * (mx + 1), outCol);
  if (colorMode === "my") return sampleLUT(RDBU, 0.5 * (my + 1), outCol);
  if (colorMode === "core") return sampleLUT(MAGMA, Math.abs(mz), outCol);
  if (colorMode === "curl") return sampleLUT(MAGMA, DATA.diag.curl[idx][nodeIdx] / DATA.caps.curl, outCol);
  if (colorMode === "helicity") return sampleLUT(RDBU, 0.5 * (DATA.diag.helicity[idx][nodeIdx] / DATA.caps.helicity + 1), outCol);
  if (colorMode === "charge") return sampleLUT(RDBU, 0.5 * (DATA.diag.charge[idx][nodeIdx] / DATA.caps.charge + 1), outCol);
  if (colorMode === "exchange") return sampleLUT(VIRIDIS, DATA.diag.exchange[idx][nodeIdx] / DATA.caps.exchange, outCol);
  return sampleLUT(MAGMA, DATA.diag.topo[idx][nodeIdx] / DATA.caps.topo, outCol);
}}

function clearGroup(grp) {{
  while (grp.children.length > 0) {{
    const ch = grp.children.pop();
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) ch.material.dispose();
  }}
}}

function buildColoredTube(ptsFlat, mzArr, radius, radialSegs = 10) {{
  const nPts = ptsFlat.length / 3;
  if (nPts < 2) return null;
  const v3 = [];
  for (let i = 0; i < nPts; i++) v3.push(new THREE.Vector3(ptsFlat[3*i], ptsFlat[3*i+1], ptsFlat[3*i+2]));
  const curve = new THREE.CatmullRomCurve3(v3);
  const segs = Math.max(nPts * 2, 16);
  const geo = new THREE.TubeGeometry(curve, segs, radius, radialSegs, false);
  const posAttr = geo.attributes.position;
  const colors = new Float32Array(posAttr.count * 3);
  const ringVerts = radialSegs + 1;
  const cTmp = new THREE.Color();
  for (let s = 0; s <= segs; s++) {{
    const u = (s / segs) * (mzArr.length - 1);
    const i0 = Math.floor(u), i1 = Math.min(mzArr.length - 1, i0 + 1), t = u - i0;
    const mzVal = mzArr[i0] + t * (mzArr[i1] - mzArr[i0]);
    sampleLUT(RDBU, 0.5 * (mzVal + 1), cTmp);
    for (let r = 0; r < ringVerts; r++) {{
      const vi = s * ringVerts + r;
      if (vi < posAttr.count) {{
        colors[3 * vi] = cTmp.r; colors[3 * vi + 1] = cTmp.g; colors[3 * vi + 2] = cTmp.b;
      }}
    }}
  }}
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return new THREE.Mesh(geo, new THREE.MeshStandardMaterial({{ vertexColors: true, roughness: 0.25, metalness: 0.15 }}));
}}

function rebuildOverlays(idx) {{
  clearGroup(coreGroup);
  const cData = DATA.cores[idx];
  if (cData && cData.pts.length >= 6) {{
    const tube = buildColoredTube(cData.pts, cData.mz, 0.026, 12);
    if (tube) coreGroup.add(tube);
  }}
  if (cData && cData.bps.length >= 3) {{
    const nBp = cData.bps.length / 3;
    for (let b = 0; b < nBp; b++) {{
      const sp = new THREE.Mesh(
        new THREE.SphereGeometry(0.062, 18, 18),
        new THREE.MeshStandardMaterial({{ color: 0xfacc15, emissive: 0xca8a04, emissiveIntensity: 0.45, roughness: 0.2 }})
      );
      sp.position.set(cData.bps[3*b], cData.bps[3*b+1], cData.bps[3*b+2]);
      coreGroup.add(sp);
    }}
  }}

  clearGroup(mStreamGroup);
  for (const sl of (DATA.m_streams[idx] || [])) {{
    const tube = buildColoredTube(sl.pts, sl.mz, 0.011, 6);
    if (tube) mStreamGroup.add(tube);
  }}

  // Exterior stray field lines + midpoint N->S directional arrowheads
  clearGroup(strayGroup);
  const strayHex = currentTheme === "light" ? 0x0284c7 : 0x38bdf8;
  for (const sl of (DATA.stray_lines[idx] || [])) {{
    const nPts = sl.pts.length / 3;
    if (nPts < 2) continue;
    const v3 = [];
    for (let i = 0; i < nPts; i++) v3.push(new THREE.Vector3(sl.pts[3*i], sl.pts[3*i+1], sl.pts[3*i+2]));
    const curve = new THREE.CatmullRomCurve3(v3);
    const mat = new THREE.MeshStandardMaterial({{ color: strayHex, transparent: true, opacity: 0.74, roughness: 0.3 }});
    strayGroup.add(new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(nPts * 2, 16), 0.0085, 6, false), mat));
    // Midpoint directional cone showing N -> S stray field direction
    const midP = curve.getPoint(0.5);
    const midT = curve.getTangent(0.5).normalize();
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.028, 0.075, 10), mat);
    cone.position.copy(midP);
    cone.quaternion.setFromUnitVectors(up, midT);
    strayGroup.add(cone);
  }}
}}

// Exact 3-axis tetrahedron-plane slicing for colored cutaway cap
function updateCrossSection(idx, cutVal) {{
  solidShellMesh.visible = showCap && sliceFrac < 0.995;
  capMesh.visible = showCap && sliceFrac < 0.995;
  const nrm = [0, 0, 0];
  nrm[cutAxis] = -1;
  clipPlane.normal.set(nrm[0], nrm[1], nrm[2]);
  clipPlane.constant = cutVal;
  if (!showCap || sliceFrac >= 0.995) return;

  const cAttr = solidShellGeo.attributes.color;
  const cTmp = new THREE.Color();
  for (let i = 0; i < DATA.b_ids.length; i++) {{
    nodeColor(DATA.b_ids[i], idx, cTmp);
    cAttr.setXYZ(i, cTmp.r, cTmp.g, cTmp.b);
  }}
  cAttr.needsUpdate = true;

  const pos = DATA.node_pos;
  const tets = DATA.tets;
  const uAx = cutAxis === 0 ? 1 : 0;
  const vAx = cutAxis === 2 ? 1 : 2;
  const capPos = [], capCol = [];
  const cA = new THREE.Color(), cB = new THREE.Color();

  for (let t = 0; t < DATA.n_tets; t++) {{
    const ids = [tets[4*t], tets[4*t+1], tets[4*t+2], tets[4*t+3]];
    const ds = ids.map((id) => pos[3*id + cutAxis] - cutVal);
    const neg = [], posI = [];
    for (let k = 0; k < 4; k++) (ds[k] <= 0 ? neg : posI).push(k);
    if (neg.length === 0 || posI.length === 0) continue;

    const pts = [], cols = [];
    for (const a of neg) {{
      for (const b of posI) {{
        const ia = ids[a], ib = ids[b];
        const frac = -ds[a] / (ds[b] - ds[a] + 1e-18);
        const p = [
          pos[3*ia] + frac * (pos[3*ib] - pos[3*ia]),
          pos[3*ia+1] + frac * (pos[3*ib+1] - pos[3*ia+1]),
          pos[3*ia+2] + frac * (pos[3*ib+2] - pos[3*ia+2])
        ];
        p[cutAxis] = cutVal;
        pts.push(p);
        nodeColor(ia, idx, cA);
        nodeColor(ib, idx, cB);
        cols.push([
          cA.r + frac * (cB.r - cA.r),
          cA.g + frac * (cB.g - cA.g),
          cA.b + frac * (cB.b - cA.b)
        ]);
      }}
    }}
    if (pts.length === 3) {{
      for (let k = 0; k < 3; k++) {{ capPos.push(...pts[k]); capCol.push(...cols[k]); }}
    }} else if (pts.length === 4) {{
      const cu = 0.25 * (pts[0][uAx] + pts[1][uAx] + pts[2][uAx] + pts[3][uAx]);
      const cv = 0.25 * (pts[0][vAx] + pts[1][vAx] + pts[2][vAx] + pts[3][vAx]);
      const ord = [0, 1, 2, 3].sort((u, v) =>
        Math.atan2(pts[u][vAx] - cv, pts[u][uAx] - cu) - Math.atan2(pts[v][vAx] - cv, pts[v][uAx] - cu)
      );
      for (const k of [ord[0], ord[1], ord[2], ord[0], ord[2], ord[3]]) {{
        capPos.push(...pts[k]); capCol.push(...cols[k]);
      }}
    }}
  }}
  capGeo.setAttribute("position", new THREE.Float32BufferAttribute(capPos, 3));
  capGeo.setAttribute("color", new THREE.Float32BufferAttribute(capCol, 3));
  capGeo.computeVertexNormals();
}}

// --- TAB 2: TOPOLOGY CANVASES (S^2 BLOCH SPHERE + AXIAL Q(z) PROFILE) ---
function drawS2Sphere(idx) {{
  const cv = document.getElementById("s2-canvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const isLight = currentTheme === "light";
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = isLight ? "#f8fafc" : "#0f172a";
  ctx.fillRect(0, 0, W, H);

  const cx = W * 0.5, cy = H * 0.52, R = H * 0.40;
  ctx.strokeStyle = isLight ? "rgba(15,23,42,0.18)" : "rgba(148,163,184,0.28)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
  ctx.beginPath(); ctx.ellipse(cx, cy, R, R * 0.32, 0, 0, 2 * Math.PI); ctx.stroke();

  ctx.fillStyle = isLight ? "#475569" : "#94a3b8";
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillText("+z", cx - 6, cy - R - 4);
  ctx.fillText("-z", cx - 6, cy + R + 11);
  ctx.fillText("S²", 8, 15);

  const vecs = DATA.frames[idx];
  const step = Math.max(1, Math.floor(DATA.n_nodes / 650));
  const cTmp = new THREE.Color();
  for (let i = 0; i < DATA.n_nodes; i += step) {{
    const mx = vecs[3*i], my = vecs[3*i+1], mz = vecs[3*i+2];
    // Tilted orthographic projection of unit sphere S^2
    const sx = cx + R * (0.86 * mx - 0.50 * my);
    const sy = cy - R * (0.94 * mz - 0.18 * (0.50 * mx + 0.86 * my));
    sampleLUT(RDBU, 0.5 * (mz + 1), cTmp);
    ctx.fillStyle = `rgba(${{Math.round(cTmp.r*255)}},${{Math.round(cTmp.g*255)}},${{Math.round(cTmp.b*255)}},0.85)`;
    ctx.fillRect(sx - 1.4, sy - 1.4, 2.8, 2.8);
  }}
}}

function drawTopoProfile(idx) {{
  const cv = document.getElementById("profile-canvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const isLight = currentTheme === "light";
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = isLight ? "#f8fafc" : "#0f172a";
  ctx.fillRect(0, 0, W, H);

  const padL = 26, padR = 10, padT = 14, padB = 18;
  const pw = W - padL - padR, ph = H - padT - padB;
  const y0 = padT + ph * 0.5;

  // Zero line
  ctx.strokeStyle = isLight ? "rgba(15,23,42,0.16)" : "rgba(148,163,184,0.22)";
  ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(W - padR, y0); ctx.stroke();
  ctx.setLineDash([]);

  const cData = DATA.cores[idx];
  if (cData && cData.zf && cData.zf.length >= 2) {{
    // Plot m_z^core(z) in coral/blue
    ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < cData.zf.length; i++) {{
      const x = padL + cData.zf[i] * pw;
      const y = y0 - Math.max(-1, Math.min(1, cData.mz[i])) * (ph * 0.44);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }}
    ctx.stroke();

    // Plot Q(z) in cyan
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < cData.zf.length; i++) {{
      const x = padL + cData.zf[i] * pw;
      const y = y0 - Math.max(-1, Math.min(1, cData.q[i])) * (ph * 0.44);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }}
    ctx.stroke();
  }}

  // Live Cut-slider cursor
  if (cutAxis === 2) {{
    const cx = padL + sliceFrac * pw;
    ctx.strokeStyle = isLight ? "#0f172a" : "#facc15";
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, H - padB); ctx.stroke();
  }}

  ctx.fillStyle = isLight ? "#475569" : "#94a3b8";
  ctx.font = "9.5px ui-monospace, monospace";
  ctx.fillText("+1", 4, padT + 6);
  ctx.fillText(" 0", 4, y0 + 3);
  ctx.fillText("-1", 4, H - padB);
  ctx.fillStyle = "#f43f5e"; ctx.fillText("— m_z core", padL + 4, 10);
  ctx.fillStyle = "#38bdf8"; ctx.fillText("— Q(z)", padL + 74, 10);
}}

// --- TAB 3: IMAGING LAB (MFM + HOLOGRAPHY + LIVE 2D SLICE VECTORS) ---
function drawImagingMaps(idx) {{
  const img = DATA.imaging[idx];
  if (!img) return;
  const N = img.n;

  // 1. MFM dHz/dz map (RdBu diverging)
  const mfmCv = document.getElementById("mfm-canvas");
  const mfmCtx = mfmCv.getContext("2d");
  const mfmImg = mfmCtx.createImageData(N, N);
  const cTmp = new THREE.Color();
  for (let j = 0; j < N; j++) {{
    for (let i = 0; i < N; i++) {{
      const val = img.mfm[(N - 1 - j) * N + i];
      sampleLUT(RDBU, 0.5 * (val + 1), cTmp);
      const p = 4 * (j * N + i);
      mfmImg.data[p] = Math.round(cTmp.r * 255);
      mfmImg.data[p+1] = Math.round(cTmp.g * 255);
      mfmImg.data[p+2] = Math.round(cTmp.b * 255);
      mfmImg.data[p+3] = 255;
    }}
  }}
  const off1 = document.createElement("canvas"); off1.width = N; off1.height = N;
  off1.getContext("2d").putImageData(mfmImg, 0, 0);
  mfmCtx.imageSmoothingEnabled = true;
  mfmCtx.drawImage(off1, 0, 0, mfmCv.width, mfmCv.height);

  // 2. Off-Axis Electron Holography (HSL in-plane induction modulated by cos(6*pi*Phi_mag) contours!)
  const holoCv = document.getElementById("holo-canvas");
  const holoCtx = holoCv.getContext("2d");
  const holoImg = holoCtx.createImageData(N, N);
  for (let j = 0; j < N; j++) {{
    for (let i = 0; i < N; i++) {{
      const k = (N - 1 - j) * N + i;
      const mx = img.pmx[k], my = img.pmy[k];
      const amp = Math.min(1, Math.hypot(mx, my));
      const hue = (Math.atan2(my, mx) / (2 * Math.PI) + 1.0) % 1.0;
      const fringe = 0.62 + 0.38 * Math.cos(6.0 * Math.PI * img.holo[k]);
      cTmp.setHSL(hue, 0.85 * Math.min(1, amp * 1.4), (0.12 + 0.52 * amp) * fringe);
      const p = 4 * (j * N + i);
      holoImg.data[p] = Math.round(cTmp.r * 255);
      holoImg.data[p+1] = Math.round(cTmp.g * 255);
      holoImg.data[p+2] = Math.round(cTmp.b * 255);
      holoImg.data[p+3] = 255;
    }}
  }}
  const off2 = document.createElement("canvas"); off2.width = N; off2.height = N;
  off2.getContext("2d").putImageData(holoImg, 0, 0);
  holoCtx.imageSmoothingEnabled = true;
  holoCtx.drawImage(off2, 0, 0, holoCv.width, holoCv.height);
}}

function draw2DSliceVectors(idx, cutVal, slabHalf) {{
  const cv = document.getElementById("slice2d-canvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const isLight = currentTheme === "light";
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = isLight ? "#f8fafc" : "#0f172a";
  ctx.fillRect(0, 0, W, H);

  const uAx = cutAxis === 0 ? 1 : 0;
  const vAx = cutAxis === 2 ? 1 : 2;
  const axNames = ["X", "Y", "Z"];
  document.getElementById("slice2d-title").textContent =
    `2D Slice (${{axNames[uAx]}}${{axNames[vAx]}}) at ${{axNames[cutAxis]}}=${{Math.round(sliceFrac*100)}}%`;

  const pos = DATA.node_pos;
  const vecs = DATA.frames[idx];
  const uMin = DATA.bounds[uAx][0], uMax = DATA.bounds[uAx][1];
  const vMin = DATA.bounds[vAx][0], vMax = DATA.bounds[vAx][1];
  const pad = 16;
  const sc = Math.min((W - 2*pad) / Math.max(uMax - uMin, 1e-4), (H - 2*pad) / Math.max(vMax - vMin, 1e-4));
  const cTmp = new THREE.Color();

  for (let i = 0; i < nArr; i++) {{
    const nid = DATA.arrow_idx[i];
    if (Math.abs(pos[3*nid + cutAxis] - cutVal) > slabHalf * 1.15) continue;
    const x = W * 0.5 + (pos[3*nid + uAx] - 0.5*(uMin+uMax)) * sc;
    const y = H * 0.5 - (pos[3*nid + vAx] - 0.5*(vMin+vMax)) * sc;
    const vu = vecs[3*nid + uAx], vv = vecs[3*nid + vAx];
    nodeColor(nid, idx, cTmp);
    const css = `rgb(${{Math.round(cTmp.r*255)}},${{Math.round(cTmp.g*255)}},${{Math.round(cTmp.b*255)}})`;
    const L = 12;
    const dx = vu * L, dy = -vv * L;
    ctx.strokeStyle = css; ctx.fillStyle = css; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(x - 0.45*dx, y - 0.45*dy); ctx.lineTo(x + 0.55*dx, y + 0.55*dy); ctx.stroke();
    const ang = Math.atan2(dy, dx);
    ctx.beginPath();
    ctx.moveTo(x + 0.55*dx, y + 0.55*dy);
    ctx.lineTo(x + 0.55*dx - 4.2*Math.cos(ang - 0.48), y + 0.55*dy - 4.2*Math.sin(ang - 0.48));
    ctx.lineTo(x + 0.55*dx - 4.2*Math.cos(ang + 0.48), y + 0.55*dy - 4.2*Math.sin(ang + 0.48));
    ctx.closePath(); ctx.fill();
  }}
}}

function applyTheme(t) {{
  currentTheme = t;
  document.documentElement.setAttribute("data-theme", t);
  const isLight = t === "light";
  scene.background = new THREE.Color(isLight ? 0xffffff : 0x090e1a);
  ghostMat.color.setHex(isLight ? 0x64748b : 0x94a3b8);
  edgeMat.color.setHex(isLight ? 0x94a3b8 : 0x64748b);
  sbarMat.color.setHex(isLight ? 0x0f172a : 0x94a3b8);
  hemi.intensity = isLight ? 1.05 : 0.90;
  document.getElementById("theme-btn").textContent = isLight ? "Dark Theme" : "Light Theme";
  rebuildOverlays(currentFrame);
  drawS2Sphere(currentFrame);
  drawTopoProfile(currentFrame);
}}

function fmtNum(v) {{
  if (Math.abs(v) >= 10) return v.toFixed(1);
  if (Math.abs(v) >= 0.1) return v.toFixed(2);
  return v.toFixed(3);
}}

function updateLegend() {{
  const titleEl = document.getElementById("cbar-title");
  const subEl = document.getElementById("cbar-sub");
  const gradEl = document.getElementById("cbar-grad");
  const minEl = document.getElementById("cbar-min");
  const midEl = document.getElementById("cbar-mid");
  const maxEl = document.getElementById("cbar-max");

  const RDBU_CSS = "linear-gradient(90deg, #2166ac, #92c5de, #f7f7f7, #f4a582, #b2182b)";
  const MAGMA_CSS = "linear-gradient(90deg, #120e36, #721f81, #dc4b69, #feaf77, #fcf5bf)";
  const VIRIDIS_CSS = "linear-gradient(90deg, #440154, #3b528b, #21918c, #5ec962, #fde725)";

  if (colorMode === "hsl") {{
    titleEl.textContent = "3D Spin (φ, m_z)"; subEl.textContent = "HSL";
    gradEl.style.background = "linear-gradient(90deg, #e11d48, #eab308, #22c55e, #06b6d4, #3b82f6, #a855f7, #e11d48)";
    minEl.textContent = "0°"; midEl.textContent = "180°"; maxEl.textContent = "360°";
  }} else if (colorMode === "core") {{
    titleEl.textContent = "Vortex Core |m_z|"; subEl.textContent = "Magma";
    gradEl.style.background = MAGMA_CSS;
    minEl.textContent = "0.0"; midEl.textContent = "0.5"; maxEl.textContent = "1.0";
  }} else if (colorMode === "curl") {{
    const cap = DATA.caps.curl;
    titleEl.textContent = "|∇×m| Vorticity"; subEl.textContent = "nm⁻¹";
    gradEl.style.background = MAGMA_CSS;
    minEl.textContent = "0"; midEl.textContent = fmtNum(0.5 * cap); maxEl.textContent = fmtNum(cap);
  }} else if (colorMode === "helicity") {{
    const cap = DATA.caps.helicity;
    titleEl.textContent = "m·(∇×m) Helicity"; subEl.textContent = "nm⁻¹";
    gradEl.style.background = RDBU_CSS;
    minEl.textContent = `-${{fmtNum(cap)}}`; midEl.textContent = "0"; maxEl.textContent = `+${{fmtNum(cap)}}`;
  }} else if (colorMode === "charge") {{
    const cap = DATA.caps.charge;
    titleEl.textContent = "−∇·m Vol. Charge"; subEl.textContent = "nm⁻¹";
    gradEl.style.background = RDBU_CSS;
    minEl.textContent = `-${{fmtNum(cap)}}`; midEl.textContent = "0"; maxEl.textContent = `+${{fmtNum(cap)}}`;
  }} else if (colorMode === "exchange") {{
    const cap = DATA.caps.exchange;
    titleEl.textContent = "|∇m|² Exchange"; subEl.textContent = "nm⁻²";
    gradEl.style.background = VIRIDIS_CSS;
    minEl.textContent = "0"; midEl.textContent = fmtNum(0.5 * cap); maxEl.textContent = fmtNum(cap);
  }} else if (colorMode === "topo") {{
    const cap = DATA.caps.topo;
    titleEl.textContent = "|Ω| Topo Density"; subEl.textContent = "nm⁻²";
    gradEl.style.background = MAGMA_CSS;
    minEl.textContent = "0"; midEl.textContent = fmtNum(0.5 * cap); maxEl.textContent = fmtNum(cap);
  }} else {{
    titleEl.textContent = colorMode; subEl.textContent = "RdBu";
    gradEl.style.background = RDBU_CSS;
    minEl.textContent = "-1.0"; midEl.textContent = "0.0"; maxEl.textContent = "+1.0";
  }}
}}

function updateFrame(idx, rebuildLines = true) {{
  currentFrame = idx;
  const vecs = DATA.frames[idx];
  const pos = DATA.node_pos;
  const bMin = DATA.bounds[cutAxis][0], bMax = DATA.bounds[cutAxis][1];
  const bSpan = bMax - bMin;
  const cutVal = bMin + sliceFrac * bSpan;
  const slabHalf = 0.085 * bSpan;
  const L0 = DATA.default_arrow_len * arrowScale;

  updateCrossSection(idx, cutVal);
  if (rebuildLines) {{
    rebuildOverlays(idx);
    drawS2Sphere(idx);
    drawImagingMaps(idx);
  }}
  drawTopoProfile(idx);
  draw2DSliceVectors(idx, cutVal, slabHalf);

  for (let i = 0; i < nArr; i++) {{
    const nid = DATA.arrow_idx[i];
    const px = pos[3 * nid], py = pos[3 * nid + 1], pz = pos[3 * nid + 2];
    const pAx = pos[3 * nid + cutAxis];
    const mx = vecs[3 * nid], my = vecs[3 * nid + 1], mz = vecs[3 * nid + 2];

    let visible = true;
    if (arrowMode === "none") visible = false;
    else if (arrowMode === "below") visible = (pAx <= cutVal + 1e-4);
    else if (arrowMode === "slab") visible = (Math.abs(pAx - cutVal) <= slabHalf);

    let isoVal = 1.0;
    if (colorMode === "hsl" || colorMode === "mz" || colorMode === "core") isoVal = Math.abs(mz);
    else if (colorMode === "mx") isoVal = Math.abs(mx);
    else if (colorMode === "my") isoVal = Math.abs(my);
    else if (colorMode === "curl") isoVal = Math.min(1, DATA.diag.curl[idx][nid] / DATA.caps.curl);
    else if (colorMode === "helicity") isoVal = Math.min(1, Math.abs(DATA.diag.helicity[idx][nid]) / DATA.caps.helicity);
    else if (colorMode === "charge") isoVal = Math.min(1, Math.abs(DATA.diag.charge[idx][nid]) / DATA.caps.charge);
    else if (colorMode === "exchange") isoVal = Math.min(1, DATA.diag.exchange[idx][nid] / DATA.caps.exchange);
    else isoVal = Math.min(1, DATA.diag.topo[idx][nid] / DATA.caps.topo);

    if (!visible || (isoCut > 0 && isoVal < isoCut)) {{
      dummy.position.set(px, py, pz);
      dummy.scale.set(0, 0, 0);
      dummy.updateMatrix();
      shafts.setMatrixAt(i, dummy.matrix);
      heads.setMatrixAt(i, dummy.matrix);
      continue;
    }}

    dir.set(mx, my, mz).normalize();
    dummy.position.set(px, py, pz);
    dummy.quaternion.setFromUnitVectors(up, dir);
    dummy.scale.set(L0, L0, L0);
    dummy.updateMatrix();
    shafts.setMatrixAt(i, dummy.matrix);
    heads.setMatrixAt(i, dummy.matrix);

    nodeColor(nid, idx, col);
    shafts.setColorAt(i, col);
    heads.setColorAt(i, col);
  }}
  shafts.instanceMatrix.needsUpdate = true;
  heads.instanceMatrix.needsUpdate = true;
  if (shafts.instanceColor) shafts.instanceColor.needsUpdate = true;
  if (heads.instanceColor) heads.instanceColor.needsUpdate = true;

  const mu = DATA.means[idx];
  const st = DATA.stats[idx];
  const mNorm = Math.hypot(mu[0], mu[1], mu[2]);
  document.getElementById("domain-badge").textContent = st.domain_cls;
  document.getElementById("topo-kv").innerHTML = `
    <div class="kv"><span class="k">|&lt;m&gt;| Net Moment</span><span class="v">${{mNorm.toFixed(4)}}</span></div>
    <div class="kv"><span class="k">Slice Q (Skyrmion)</span><span class="v">${{st.q_mid >= 0 ? "+" : ""}}${{st.q_mid.toFixed(3)}}</span></div>
    <div class="kv"><span class="k">Net Helicity ⟨H⟩</span><span class="v">${{st.mean_hel >= 0 ? "+" : ""}}${{st.mean_hel.toFixed(3)}} nm⁻¹</span></div>
    <div class="kv"><span class="k">Bloch Points</span><span class="v">${{st.n_bp}}</span></div>
    <div class="kv"><span class="k">rms |∇×m|</span><span class="v">${{st.rms_curl.toFixed(3)}} nm⁻¹</span></div>
    <div class="kv"><span class="k">rms |∇·m|</span><span class="v">${{st.rms_chg.toFixed(3)}} nm⁻¹</span></div>
  `;
  const fl = document.getElementById("frame-label");
  if (fl) fl.textContent = DATA.labels[idx];
}}

// Tab switching
function switchTab(name) {{
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${{name}}`));
}}
document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

// 3-Axis Cut selector
const axLetters = ["X", "Y", "Z"];
document.querySelectorAll(".axis-btn").forEach((b) => {{
  b.addEventListener("click", () => {{
    cutAxis = parseInt(b.dataset.axis, 10);
    document.querySelectorAll(".axis-btn").forEach((x) => x.classList.toggle("active", x === b));
    document.getElementById("slice-lbl").textContent = `${{axLetters[cutAxis]}}-Cut`;
    updateFrame(currentFrame, false);
  }});
}});

// Camera presets
let camTargetPos = null;
const CAM_PRESETS = {{
  iso: [2.35, 1.85, 2.55], "111": [2.25, 2.25, 2.25],
  xy: [0.001, 0.001, 3.65], xz: [0.001, -3.65, 0.001], yz: [3.65, 0.001, 0.001]
}};
document.querySelectorAll("[data-cam]").forEach((btn) => {{
  btn.addEventListener("click", () => {{
    const p = CAM_PRESETS[btn.dataset.cam];
    camTargetPos = new THREE.Vector3(p[0], p[1], p[2]);
  }});
}});

// Controls
document.getElementById("slice-sl").addEventListener("input", (e) => {{
  sliceFrac = parseFloat(e.target.value);
  document.getElementById("slice-val").textContent = `${{Math.round(sliceFrac * 100)}}%`;
  updateFrame(currentFrame, false);
}});
document.getElementById("arrow-mode").addEventListener("change", (e) => {{ arrowMode = e.target.value; updateFrame(currentFrame, false); }});
document.getElementById("iso-sl").addEventListener("input", (e) => {{
  isoCut = parseFloat(e.target.value);
  document.getElementById("iso-val").textContent = `${{Math.round(isoCut * 100)}}%`;
  updateFrame(currentFrame, false);
}});
document.getElementById("scale-sl").addEventListener("input", (e) => {{
  arrowScale = parseFloat(e.target.value);
  document.getElementById("scale-val").textContent = arrowScale.toFixed(2);
  updateFrame(currentFrame, false);
}});
document.getElementById("color-mode").addEventListener("change", (e) => {{ colorMode = e.target.value; updateLegend(); updateFrame(currentFrame, false); }});
document.getElementById("chk-cap").addEventListener("change", (e) => {{ showCap = e.target.checked; updateFrame(currentFrame, false); }});
document.getElementById("chk-core").addEventListener("change", (e) => {{ coreGroup.visible = e.target.checked; }});
document.getElementById("chk-mstream").addEventListener("change", (e) => {{ mStreamGroup.visible = e.target.checked; }});
document.getElementById("chk-stray").addEventListener("change", (e) => {{ strayGroup.visible = e.target.checked; }});
document.getElementById("theme-btn").addEventListener("click", () => applyTheme(currentTheme === "dark" ? "light" : "dark"));
document.getElementById("hud-toggle").addEventListener("click", () => {{
  const hud = document.getElementById("hud");
  hud.classList.toggle("hidden");
  document.getElementById("hud-toggle").textContent = hud.classList.contains("hidden") ? "Show UI" : "Hide UI";
}});
document.getElementById("png-btn").addEventListener("click", () => {{
  const prevRatio = renderer.getPixelRatio();
  renderer.setPixelRatio(Math.max(2, window.devicePixelRatio || 2));
  renderer.render(scene, camera);
  const url = renderer.domElement.toDataURL("image/png");
  renderer.setPixelRatio(prevRatio);
  const a = document.createElement("a");
  a.href = url; a.download = `${{DATA.title.toLowerCase().replace(/[^a-z0-9]+/g, "_")}}_3d.png`; a.click();
}});
document.getElementById("save-img-btn").addEventListener("click", () => {{
  const out = document.createElement("canvas");
  out.width = 600; out.height = 420;
  const ctx = out.getContext("2d");
  ctx.fillStyle = currentTheme === "light" ? "#ffffff" : "#090e1a";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(document.getElementById("mfm-canvas"), 20, 20, 175, 175);
  ctx.drawImage(document.getElementById("holo-canvas"), 215, 20, 175, 175);
  ctx.drawImage(document.getElementById("slice2d-canvas"), 410, 20, 170, 175);
  ctx.drawImage(document.getElementById("s2-canvas"), 20, 215, 270, 180);
  ctx.drawImage(document.getElementById("profile-canvas"), 310, 215, 270, 180);
  const a = document.createElement("a");
  a.href = out.toDataURL("image/png"); a.download = "ferrofem_diagnostics_panel.png"; a.click();
}});

let playing = false, lastTick = 0;
if (DATA.frames.length > 1) {{
  document.getElementById("anim-controls").style.display = "block";
  const sl = document.getElementById("frame-sl");
  sl.max = String(DATA.frames.length - 1);
  sl.addEventListener("input", (e) => updateFrame(parseInt(e.target.value, 10), true));
  const btn = document.getElementById("play-btn");
  btn.addEventListener("click", () => {{ playing = !playing; btn.textContent = playing ? "Pause" : "Play"; }});
}}

window.addEventListener("keydown", (e) => {{
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "1") switchTab("view");
  else if (e.key === "2") switchTab("topo");
  else if (e.key === "3") switchTab("img");
  else if (e.key === "h" || e.key === "H") document.getElementById("hud-toggle").click();
  else if (e.key === "l" || e.key === "L") document.getElementById("theme-btn").click();
  else if (e.key === " " && DATA.frames.length > 1) {{ e.preventDefault(); document.getElementById("play-btn").click(); }}
  else if (e.key === "ArrowRight" && DATA.frames.length > 1) {{
    const next = (currentFrame + 1) % DATA.frames.length;
    document.getElementById("frame-sl").value = String(next); updateFrame(next, true);
  }} else if (e.key === "ArrowLeft" && DATA.frames.length > 1) {{
    const prev = (currentFrame - 1 + DATA.frames.length) % DATA.frames.length;
    document.getElementById("frame-sl").value = String(prev); updateFrame(prev, true);
  }}
}});

applyTheme(currentTheme);
updateLegend();
updateFrame(0, true);

window.addEventListener("resize", () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});

function animate(ts) {{
  requestAnimationFrame(animate);
  if (camTargetPos) {{
    camera.position.lerp(camTargetPos, 0.12);
    if (camera.position.distanceTo(camTargetPos) < 0.015) {{ camera.position.copy(camTargetPos); camTargetPos = null; }}
  }}
  if (playing && DATA.frames.length > 1 && ts - lastTick > 220) {{
    lastTick = ts;
    const next = (currentFrame + 1) % DATA.frames.length;
    document.getElementById("frame-sl").value = String(next);
    updateFrame(next, true);
  }}
  controls.update();
  renderer.render(scene, camera);
}}
requestAnimationFrame(animate);
</script>
</body>
</html>
"""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
