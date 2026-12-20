#!/usr/bin/env python3
"""3D Chaotic Stacked Plate/Hexagonal Magnetite Cluster — Exact GJK Zero-Overlap + GPU Loop & FORC.

Builds a dense, chaotically stacked 3D agglomerate of 20-45 thin hexagonal (or circular)
magnetite platelets (resembling Thermobacter TOR39 SEM clusters in Roberts et al., 2017, Fig. 5d-f)
with **mathematically guaranteed zero overlap** via 3D GJK convex-hull collision detection and
ballistic ray compaction (producing realistic face-to-face stacks, T-junctions, and tilted plates).

Runs on both Colab T4 (16 GB VRAM) and A100 (40/80 GB VRAM):
  - Preset `cluster24_t4`: 24 hex plates (D=180-250 nm, h=35-48 nm, n_rad=8, n_z=3 -> 868 nodes/plate,
    N=20,832, G_sym=3.23 GB, ~5 GB peak VRAM on T4).
  - Preset `cluster30_t4`: 30 hex plates (D=180-250 nm, h=35-48 nm, n_rad=8, n_z=3 -> 868 nodes/plate,
    N=26,040, G_sym=5.05 GB, ~7.5 GB peak VRAM on T4).
  - Preset `cluster40_t4`: 40 hex plates (D=180-250 nm, h=35-48 nm, n_rad=7, n_z=3 -> 676 nodes/plate,
    N=27,040, G_sym=5.45 GB, ~8.0 GB peak VRAM on T4).
  - Preset `cluster45_a100`: 45 hex plates (D=260-420 nm, h=38-55 nm, n_rad=10, n_z=4 -> 1,655 nodes/plate,
    N=74,475, G_sym=41.3 GB, ~46 GB peak VRAM on A100 80 GB).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch

from ferrofem import (
    make_disk_mesh,
    merge_meshes,
    make_model,
    PureGPUBatchedSolver,
    MatrixFreeHybridGPUSolver,
    has_cuda,
    recommended_gpu_precision,
    normalize,
    magnetite,
)
from ferrofem.mesh import build_tet_mesh


def _atomic_savez(path: Path, compressed: bool = False, **arrays) -> None:
    """Write .npz atomically via temp file + os.replace so disconnects never corrupt checkpoints."""
    tmp_path = path.with_name(path.name + ".tmp.npz")
    if compressed:
        np.savez_compressed(tmp_path, **arrays)
    else:
        np.savez(tmp_path, **arrays)
    os.replace(tmp_path, path)


def _free_mem(reset_peak: bool = False) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()


def _gpu_vram_info() -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    alloc = torch.cuda.memory_allocated() / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return round(alloc, 3), round(peak, 3)


def _total_gpu_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)


def _auto_greens_max_n_cluster(requested: int, precision: str = "fp64") -> int:
    if requested > 0:
        return requested
    vram = _total_gpu_vram_gb()
    scale = math.sqrt(2.0) if precision == "mixed" else 1.0
    if vram >= 70.0:
        return int(85000 * scale)
    if vram >= 35.0:
        return int(55000 * scale)
    if vram >= 20.0:
        return int(40000 * scale)
    if vram >= 14.0:
        return int(32000 * scale)  # T4 15-16 GB -> N<=32k (FP64) or N<=45k (FP32 mixed)
    return int(18000 * scale)


# ---------------------------------------------------------------------------
# Exact 3D GJK Convex-Polytope Collision Detection for Thin Platelets
# ---------------------------------------------------------------------------

def _plate_hull_vertices(radius: float, half_h: float, n_sides: int = 6) -> np.ndarray:
    """Return (2*n_sides, 3) convex hull vertices of a prism in local coordinates."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    bot = np.column_stack([x, y, np.full(n_sides, -half_h)])
    top = np.column_stack([x, y, np.full(n_sides, +half_h)])
    return np.vstack([bot, top])


def _support(pts_a: np.ndarray, pts_b: np.ndarray, d: np.ndarray) -> np.ndarray:
    ia = int(np.argmax(pts_a @ d))
    ib = int(np.argmin(pts_b @ d))
    return pts_a[ia] - pts_b[ib]


def _handle_simplex(simplex: list[np.ndarray], d: np.ndarray) -> tuple[bool, list[np.ndarray], np.ndarray]:
    if len(simplex) == 2:
        b, a = simplex[0], simplex[1]
        ab = b - a
        ao = -a
        if np.dot(ab, ao) > 0.0:
            d_new = np.cross(np.cross(ab, ao), ab)
            if np.dot(d_new, d_new) < 1e-24:
                return True, simplex, d
            return False, simplex, d_new
        return False, [a], ao

    if len(simplex) == 3:
        c, b, a = simplex[0], simplex[1], simplex[2]
        ab = b - a
        ac = c - a
        ao = -a
        abc = np.cross(ab, ac)
        if np.dot(np.cross(abc, ac), ao) > 0.0:
            if np.dot(ac, ao) > 0.0:
                d_new = np.cross(np.cross(ac, ao), ac)
                if np.dot(d_new, d_new) < 1e-24:
                    return True, simplex, d
                return False, [c, a], d_new
            return _handle_simplex([b, a], ao)
        if np.dot(np.cross(ab, abc), ao) > 0.0:
            return _handle_simplex([b, a], ao)
        if np.dot(abc, ao) > 0.0:
            return False, simplex, abc
        return False, [b, c, a], -abc

    # Tetrahedron (len == 4)
    d_pt, c, b, a = simplex[0], simplex[1], simplex[2], simplex[3]
    ab = b - a
    ac = c - a
    ad = d_pt - a
    ao = -a
    abc = np.cross(ab, ac)
    acd = np.cross(ac, ad)
    adb = np.cross(ad, ab)
    if np.dot(abc, ao) > 0.0:
        return _handle_simplex([c, b, a], ao)
    if np.dot(acd, ao) > 0.0:
        return _handle_simplex([d_pt, c, a], ao)
    if np.dot(adb, ao) > 0.0:
        return _handle_simplex([b, d_pt, a], ao)
    return True, simplex, d


def gjk_intersect(pts_a: np.ndarray, pts_b: np.ndarray, max_iter: int = 40) -> bool:
    """Exact 3D GJK intersection test between two convex point clouds."""
    d = pts_b.mean(axis=0) - pts_a.mean(axis=0)
    if np.dot(d, d) < 1e-24:
        return True
    simplex = [_support(pts_a, pts_b, d)]
    d = -simplex[0]
    if np.dot(d, d) < 1e-24:
        return True

    for _ in range(max_iter):
        a = _support(pts_a, pts_b, d)
        if np.dot(a, d) < 0.0:
            return False
        simplex.append(a)
        hit, simplex, d = _handle_simplex(simplex, d)
        if hit:
            return True
        if np.dot(d, d) < 1e-24:
            return True
    return False


def _random_rotation(rng: np.random.Generator, flatten_bias: float = 0.0) -> np.ndarray:
    """Uniform random SO(3) matrix, or biased toward flat/sub-horizontal plates if flatten_bias > 0."""
    if flatten_bias <= 0.0:
        Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        return Q
    # Tilt angle biased toward horizontal while keeping full 3D randomness
    phi = rng.uniform(0.0, 2.0 * math.pi)
    psi = rng.uniform(0.0, 2.0 * math.pi)
    u = rng.uniform(0.0, 1.0)
    cos_t = u ** (1.0 / (1.0 + 3.0 * flatten_bias))
    theta = math.acos(cos_t)
    ca, sa = math.cos(phi), math.sin(phi)
    cb, sb = math.cos(theta), math.sin(theta)
    cc, sc = math.cos(psi), math.sin(psi)
    Rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cb, -sb], [0.0, sb, cb]])
    Rz2 = np.array([[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]])
    return Rz1 @ Rx @ Rz2


def build_chaotic_plate_cluster(
    n_plates: int = 30,
    d_range_nm: tuple[float, float] = (180.0, 250.0),
    h_range_nm: tuple[float, float] = (35.0, 48.0),
    n_rad: int = 8,
    n_z: int = 3,
    shape: str = "hex",
    min_gap_nm: float = 6.0,
    flatten_bias: float = 0.25,
    n_rays: int = 10,
    seed: int = 202612,
):
    """Build a dense, chaotically stacked 3D cluster of non-overlapping magnetite platelets.

    Uses ballistic ray compaction + exact 3D GJK on inflated convex hulls (padded by 0.5*min_gap)
    so platelets pile up into realistic face-to-face stacks and tilted T-junctions with
    strictly zero overlap.
    """
    rng = np.random.default_rng(seed)
    base_unit = make_disk_mesh(1.0, 1.0, n_rad=n_rad, n_z=n_z, shape=shape)
    n_sides = 6 if shape == "hex" else 18
    gap_m = min_gap_nm * 1e-9
    half_gap = 0.5 * gap_m

    plates = []
    centers = []
    bound_r = []
    inflated_hulls = []
    diams_nm = []
    heights_nm = []
    rotations = []

    for idx in range(n_plates):
        d_m = float(rng.uniform(d_range_nm[0], d_range_nm[1])) * 1e-9
        h_m = float(rng.uniform(h_range_nm[0], h_range_nm[1])) * 1e-9
        R_m = 0.5 * d_m
        H_half = 0.5 * h_m
        Q = _random_rotation(rng, flatten_bias=flatten_bias)

        # Scaled & rotated FEM mesh centered at local origin
        c = base_unit.coords.copy()
        c[:, 0] *= d_m
        c[:, 1] *= d_m
        c[:, 2] *= h_m
        c = c @ Q.T
        g = build_tet_mesh(c, base_unit.tets.copy())

        # Inflated convex hull for exact >= min_gap_nm GJK collision check
        hull_local = _plate_hull_vertices(R_m + half_gap, H_half + half_gap, n_sides=n_sides)
        hull_rot = hull_local @ Q.T
        br = float(math.sqrt((R_m + half_gap) ** 2 + (H_half + half_gap) ** 2))

        if idx == 0:
            pos = np.zeros(3, dtype=np.float64)
        else:
            c_arr = np.asarray(centers, dtype=np.float64)
            br_arr = np.asarray(bound_r, dtype=np.float64)
            com = c_arr.mean(axis=0)
            best_pos = None
            best_dist2 = float("inf")

            def _collides(cand_pos: np.ndarray) -> bool:
                dists = np.linalg.norm(c_arr - cand_pos[None, :], axis=1)
                near_ids = np.where(dists < (br_arr + br))[0]
                if len(near_ids) == 0:
                    return False
                cand_hull = hull_rot + cand_pos[None, :]
                for j in near_ids:
                    if gjk_intersect(cand_hull, inflated_hulls[int(j)]):
                        return True
                return False

            max_r_cluster = float(np.max(np.linalg.norm(c_arr - com[None, :], axis=1) + br_arr))
            t_outer = max_r_cluster + br + 2.0 * gap_m

            for _ in range(n_rays):
                ray = rng.standard_normal(3)
                ray /= np.linalg.norm(ray)
                # Aim slightly off-center toward a random existing plate or COM for natural interlocking
                anchor = com if rng.random() < 0.6 else c_arr[int(rng.integers(0, len(c_arr)))]

                lo, hi = 0.0, t_outer
                while _collides(anchor + hi * ray):
                    hi *= 1.5
                # Binary search to ~1 nm precision
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    if _collides(anchor + mid * ray):
                        lo = mid
                    else:
                        hi = mid
                cand = anchor + hi * ray
                d2 = float(np.sum((cand - com) ** 2))
                if d2 < best_dist2:
                    best_dist2 = d2
                    best_pos = cand

            pos = best_pos

        centers.append(pos)
        bound_r.append(br)
        inflated_hulls.append(hull_rot + pos[None, :])
        plates.append(g)
        diams_nm.append(d_m * 1e9)
        heights_nm.append(h_m * 1e9)
        rotations.append(Q)

    # Strict post-placement verification across all pairs
    n_overlaps = 0
    for i in range(n_plates):
        for j in range(i + 1, n_plates):
            if np.linalg.norm(centers[i] - centers[j]) < (bound_r[i] + bound_r[j]):
                if gjk_intersect(inflated_hulls[i], inflated_hulls[j]):
                    n_overlaps += 1
    assert n_overlaps == 0, f"Detected {n_overlaps} overlapping plate pairs!"

    shifts = [tuple(p.tolist()) for p in centers]
    mesh = merge_meshes(plates, shifts=shifts)

    # Compute cluster packing metrics
    total_mag_vol = float(mesh.total_volume)
    c_all = np.asarray(centers, dtype=np.float64)
    # Bounding sphere of cluster
    max_extent = 0.0
    for p, br in zip(centers, bound_r):
        max_extent = max(max_extent, float(np.linalg.norm(p - c_all.mean(axis=0))) + br)
    cluster_vol = (4.0 / 3.0) * math.pi * (max_extent ** 3)
    packing_vf = total_mag_vol / max(cluster_vol, 1e-30)

    info = {
        "n_plates": int(n_plates),
        "shape": shape,
        "n_nodes": int(mesh.n_nodes),
        "n_tets": int(mesh.n_tets),
        "n_bnodes": int(mesh.n_bnodes),
        "mean_D_nm": round(float(np.mean(diams_nm)), 1),
        "mean_h_nm": round(float(np.mean(heights_nm)), 1),
        "min_gap_nm": float(min_gap_nm),
        "n_overlaps": int(n_overlaps),
        "cluster_diameter_nm": round(2.0 * max_extent * 1e9, 1),
        "effective_packing_vf": round(packing_vf, 4),
        "centers_nm": (c_all * 1e9).astype(np.float32),
        "diams_nm": np.asarray(diams_nm, dtype=np.float32),
        "heights_nm": np.asarray(heights_nm, dtype=np.float32),
        "rotations": np.asarray(rotations, dtype=np.float32),
    }
    return mesh, info


def plot_cluster_3d(name: str, info: dict, out_png: Path) -> str:
    """Render actual 3D shaded hexagonal/disk platelets from two views (oblique & top-down SEM style)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    centers = info["centers_nm"]
    diams = info["diams_nm"]
    heights = info["heights_nm"]
    rots = info["rotations"]
    n_sides = 6 if info["shape"] == "hex" else 16

    fig = plt.figure(figsize=(12.4, 5.4), dpi=210)
    cmap = plt.get_cmap("tab20")

    for view_idx, (elev, azim, subtitle) in enumerate([
        (24, 38, "Oblique 3D View (Zero-Overlap GJK Packed)"),
        (82, -60, "Top-Down SEM-Like View"),
    ]):
        ax = fig.add_subplot(1, 2, view_idx + 1, projection="3d")
        all_pts = []
        for i in range(info["n_plates"]):
            R = 0.5 * float(diams[i])
            H = 0.5 * float(heights[i])
            angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
            x, y = R * np.cos(angles), R * np.sin(angles)
            bot = np.column_stack([x, y, np.full(n_sides, -H)]) @ rots[i].T + centers[i]
            top = np.column_stack([x, y, np.full(n_sides, +H)]) @ rots[i].T + centers[i]
            all_pts.append(bot)
            all_pts.append(top)

            faces = [bot.tolist(), top.tolist()]
            for s in range(n_sides):
                sn = (s + 1) % n_sides
                faces.append([bot[s].tolist(), bot[sn].tolist(), top[sn].tolist(), top[s].tolist()])
            col = cmap(i % 20)
            poly = Poly3DCollection(faces, facecolors=col, edgecolors="k", linewidths=0.35, alpha=0.88)
            ax.add_collection3d(poly)

        pts = np.vstack(all_pts)
        mins, maxs = pts.min(axis=0), pts.max(axis=0)
        mid = 0.5 * (mins + maxs)
        span = 0.52 * float(np.max(maxs - mins))
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(mid[2] - span, mid[2] + span)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X (nm)", fontsize=8.5)
        ax.set_ylabel("Y (nm)", fontsize=8.5)
        ax.set_zlabel("Z (nm)", fontsize=8.5)
        ax.set_title(
            f"{subtitle}\n{info['n_plates']} {info['shape']} plates, f_V~{info['effective_packing_vf']:.1%}, "
            f"min_gap>={info['min_gap_nm']:.0f} nm, N={info['n_nodes']:,}",
            fontsize=9.2,
        )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def compute_forc_distribution(
    B_grid_mT: np.ndarray,
    M_grid: np.ndarray,
    sf: int = 3,
    min_points: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = len(B_grid_mT)
    Ba_2d = B_grid_mT[:, None] * np.ones((1, K))
    Bb_2d = np.ones((K, 1)) * B_grid_mT[None, :]
    Bc = 0.5 * (Bb_2d - Ba_2d)
    Bu = 0.5 * (Bb_2d + Ba_2d)
    rho = np.full((K, K), np.nan, dtype=np.float64)
    valid = np.isfinite(M_grid)

    for i in range(K):
        i0, i1 = max(0, i - sf), min(K, i + sf + 1)
        for j in range(i, K):
            if not valid[i, j]:
                continue
            j0, j1 = max(0, j - sf), min(K, j + sf + 1)
            sub_valid = valid[i0:i1, j0:j1]
            n_pts = int(np.count_nonzero(sub_valid))
            if n_pts < min_points:
                continue
            ba_loc = Ba_2d[i0:i1, j0:j1][sub_valid] - B_grid_mT[i]
            bb_loc = Bb_2d[i0:i1, j0:j1][sub_valid] - B_grid_mT[j]
            m_loc = M_grid[i0:i1, j0:j1][sub_valid]
            if np.ptp(ba_loc) < 1e-12 or np.ptp(bb_loc) < 1e-12:
                continue
            X = np.column_stack([np.ones(n_pts), ba_loc, ba_loc * ba_loc, bb_loc, bb_loc * bb_loc, ba_loc * bb_loc])
            coeffs, _, rank, _ = np.linalg.lstsq(X, m_loc, rcond=None)
            if rank < 6:
                continue
            rho[i, j] = -0.5 * float(coeffs[5])
    return rho, Bc, Bu


def plot_forc_3panel(name: str, B_grid_mT: np.ndarray, M_grid: np.ndarray, sf: int, out_png: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, SymLogNorm

    rho, Bc, Bu = compute_forc_distribution(B_grid_mT, M_grid, sf=sf)
    fin = rho[np.isfinite(rho)]
    rho_max = float(np.max(fin)) if fin.size else 0.0
    rho_min = float(np.min(fin)) if fin.size else 0.0
    vmax = max(abs(rho_max), abs(rho_min), 1e-12)
    peak_Bc = peak_Bu = None
    if fin.size:
        pi, pj = np.unravel_index(int(np.nanargmax(rho)), rho.shape)
        peak_Bc = round(float(Bc[pi, pj]), 2)
        peak_Bu = round(float(Bu[pi, pj]), 2)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=220)
    K = len(B_grid_mT)
    cmap_c = plt.get_cmap("viridis")
    valid_rows = [i for i in range(K) if np.any(np.isfinite(M_grid[i, i:]))]
    for rank_i, i in enumerate(valid_rows):
        row = M_grid[i, i:]
        mask = np.isfinite(row)
        if np.count_nonzero(mask) < 2:
            continue
        ax1.plot(B_grid_mT[i:][mask], row[mask], color=cmap_c(rank_i / max(len(valid_rows) - 1, 1)), lw=0.75, alpha=0.82)
    diag = np.diag(M_grid)
    dmask = np.isfinite(diag)
    if np.any(dmask):
        ax1.plot(B_grid_mT[dmask], diag[dmask], color="black", lw=1.7, label="Major descending")
    ax1.axhline(0.0, color="0.75", lw=0.6, ls="--")
    ax1.axvline(0.0, color="0.75", lw=0.6, ls="--")
    ax1.set_xlabel(r"$B_b$ (mT)")
    ax1.set_ylabel(r"$M / M_s$")
    ax1.set_ylim(-1.08, 1.08)
    ax1.set_title(f"{name}: {len(valid_rows)} FORCs")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, alpha=0.25)

    rho_m = np.ma.masked_invalid(rho)
    pcm = ax2.pcolormesh(Bc, Bu, rho_m, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), shading="auto")
    ax2.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.65)
    ax2.set_xlabel(r"$B_c$ (mT)")
    ax2.set_ylabel(r"$B_u$ (mT)")
    ax2.set_xlim(left=0.0)
    ax2.set_title(f"Linear FORC (SF={sf}, peak=({peak_Bc}, {peak_Bu}) mT)")
    ax2.grid(True, alpha=0.25)
    fig.colorbar(pcm, ax=ax2, pad=0.02, label=r"$\rho$ (mT$^{-2}$)")

    lt = max(0.04 * vmax, 1e-12)
    pcm3 = ax3.pcolormesh(Bc, Bu, rho_m, cmap="RdBu_r", norm=SymLogNorm(linthresh=lt, vmin=-vmax, vmax=vmax), shading="auto")
    ax3.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.65)
    ax3.set_xlabel(r"$B_c$ (mT)")
    ax3.set_ylabel(r"$B_u$ (mT)")
    ax3.set_xlim(left=0.0)
    ax3.set_title(f"SymLog FORC (SF={sf})")
    ax3.grid(True, alpha=0.25)
    fig.colorbar(pcm3, ax=ax3, pad=0.02, label=r"$\rho$ SymLog")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return {
        "sf": int(sf),
        "rho_max": round(rho_max, 6),
        "rho_min": round(rho_min, 6),
        "peak_Bc_mT": peak_Bc,
        "peak_Bu_mT": peak_Bu,
        "figure": str(out_png),
    }


def _fibonacci_sphere_dirs(n: int) -> np.ndarray:
    if n <= 1:
        u = np.array([1.0, 0.02, 0.01], dtype=np.float64)
        return (u / np.linalg.norm(u))[None, :]
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    dirs = []
    for k in range(n):
        z = 1.0 - 2.0 * (k + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = 2.0 * math.pi * k / golden
        dirs.append([r * math.cos(phi), r * math.sin(phi), z])
    return np.asarray(dirs, dtype=np.float64)


def plot_xforc_comparison(name: str, B_grid_mT: np.ndarray, grids: dict[str, np.ndarray], sf: int, out_png: Path) -> str:
    """Plot 5-panel comparison: FORC, remFORC, iFORC, tfFORC, tFORC (Roberts et al. 2017 Fig. 5a-c)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    panels = [
        ("FORC (Total)", grids["FORC"]),
        ("remFORC (Bb -> 0)", grids["remFORC"]),
        ("iFORC (FORC - remFORC)", grids["iFORC"]),
        ("tfFORC (Bb -> 0 -> Bb)", grids["tfFORC"]),
        ("tFORC (FORC - tfFORC)", grids["tFORC"]),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(21.5, 4.3), dpi=200, sharex=True, sharey=True)
    for idx, (title, M_g) in enumerate(panels):
        ax = axes[idx]
        rho, Bc, Bu = compute_forc_distribution(B_grid_mT, M_g, sf=sf)
        fin = rho[np.isfinite(rho)]
        vmax = max(float(np.max(np.abs(fin))) if fin.size else 1e-12, 1e-12)
        norm = SymLogNorm(linthresh=max(0.04 * vmax, 1e-12), vmin=-vmax, vmax=vmax)
        pcm = ax.pcolormesh(Bc, Bu, np.ma.masked_invalid(rho), cmap="RdBu_r", norm=norm, shading="auto")
        ax.axhline(0.0, color="k", lw=0.7, ls="--", alpha=0.6)
        ax.set_xlim(left=0.0)
        ax.set_xlabel(r"$B_c$ (mT)")
        if idx == 0:
            ax.set_ylabel(r"$B_u$ (mT)")
        ax.set_title(title, fontsize=10.0)
        ax.grid(True, alpha=0.22)
        fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.046)

    fig.suptitle(f"{name} — Full xFORC Decomposition (SF={sf}, SymLog)", fontsize=12.0, y=1.02)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


from benchmarks.forc_sampling import build_adaptive_field_grid, resample_irregular_forc_to_uniform


def run_cluster_suite(
    name: str,
    n_plates: int,
    d_range_nm: tuple[float, float],
    h_range_nm: tuple[float, float],
    n_rad: int,
    n_z: int,
    shape: str,
    min_gap_nm: float,
    flatten_bias: float,
    b_max_mT: float,
    loop_step_mT: float,
    forc_step_mT: float,
    forc_grid: str,
    n_adaptive_pts: int,
    min_step_mT: float,
    max_step_mT: float,
    eval_step_mT: float,
    n_orient: int,
    with_xforc: bool,
    batch_size: int,
    tol: float,
    maxit: int,
    max_alpha: float,
    sf_list: list[int],
    run_loops: bool,
    run_forc: bool,
    device_str: str,
    gpu_greens_max_n: int,
    solver_mode: str,
    precision: str,
    verify_parity: bool,
    ckpt_every: int,
    out_dir: Path,
    seed: int = 202612,
) -> dict:
    _free_mem(reset_peak=True)
    t0 = time.perf_counter()
    use_cuda = (device_str == "cuda") or (device_str == "auto" and has_cuda())
    dev = torch.device("cuda" if use_cuda else "cpu")
    if forc_grid == "irregular":
        forc_grid = "adaptive"
    precision_eff = recommended_gpu_precision(dev) if precision == "auto" else precision

    print(f"[Build {name}] Packing {n_plates} {shape} magnetite plates via 3D GJK (gap >= {min_gap_nm} nm)...", flush=True)
    mesh, info = build_chaotic_plate_cluster(
        n_plates=n_plates,
        d_range_nm=d_range_nm,
        h_range_nm=h_range_nm,
        n_rad=n_rad,
        n_z=n_z,
        shape=shape,
        min_gap_nm=min_gap_nm,
        flatten_bias=flatten_bias,
        seed=seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"  Cluster ready: {info['n_plates']} plates, N={info['n_nodes']:,}, Nb={info['n_bnodes']:,}, "
        f"mean D={info['mean_D_nm']} nm, mean h={info['mean_h_nm']} nm, f_V~{info['effective_packing_vf']:.1%}, "
        f"overlaps={info['n_overlaps']}",
        flush=True,
    )

    mats_by_sub = {}
    base_mat = magnetite(20.0)
    for pid in range(1, n_plates + 1):
        m_p = dict(base_mat)
        m_p["crystal_R"] = info["rotations"][pid - 1].astype(np.float64)
        mats_by_sub[pid] = m_p

    t_init0 = time.perf_counter()
    max_n = _auto_greens_max_n_cluster(gpu_greens_max_n, precision=precision_eff)
    if solver_mode == "matrix_free":
        use_matrix_free = True
    elif solver_mode == "greens":
        use_matrix_free = False
    else:
        use_matrix_free = mesh.n_nodes > max_n

    # In matrix_free mode, build FerroFEM on CPU so no duplicate GPU BEM buffers or G_sym are allocated.
    # In mixed greens mode, pass gpu_greens_max_n=1 so BEM is GPU-accelerated for fast G_sym build without
    # allocating an extra FP64 G_sym_t copy on GPU before PureGPUBatchedSolver uploads FP32 G_sym.
    model = make_model(
        mesh,
        base_mat,
        device=("cpu" if use_matrix_free else ("cuda" if use_cuda else "cpu")),
        use_demag=True,
        demag_backend="hybrid",
        materials_by_subdomain=mats_by_sub,
        gpu_greens_max_n=(1 if (not use_matrix_free and precision_eff == "mixed") else max_n),
    )

    parity_info = None
    if verify_parity:
        rng_p = np.random.default_rng(12345)
        m_test = normalize(rng_p.standard_normal((mesh.n_nodes, 3)))
        E_cpu, g_cpu = model.eg(m_test, in_kT=True)

    if use_matrix_free:
        solver = MatrixFreeHybridGPUSolver(model, dev, precision=precision_eff)
        solver_label = "MatrixFreeHybridGPUSolver"
    else:
        solver = PureGPUBatchedSolver(model, dev, precision=precision_eff)
        solver_label = "PureGPUBatchedSolver"
    from benchmarks.forc_guard import CheckedSweep, fingerprint
    verifier = solver if precision_eff == 'fp64' else MatrixFreeHybridGPUSolver(model, dev, precision='fp64')
    config = dict(name=name, tol=tol, maxit=maxit, max_alpha=max_alpha, precision=precision_eff,
                  backend=solver_label, batch=batch_size, material=base_mat, seed=seed,
                  grid=[b_max_mT,loop_step_mT,forc_step_mT,forc_grid,n_adaptive_pts,min_step_mT,
                        max_step_mT,eval_step_mT,n_orient,with_xforc,run_loops], protocol=3)
    out_dir = out_dir / ('checked_'+fingerprint(config,mesh.coords,mesh.tets,info['rotations']))
    checked = CheckedSweep(solver,verifier,out_dir)
    print('Checked output:',out_dir,flush=True)
    del model
    _free_mem(reset_peak=False)

    if verify_parity:
        Mx_t = torch.as_tensor(m_test[:, 0:1], dtype=torch.float64, device=dev)
        My_t = torch.as_tensor(m_test[:, 1:2], dtype=torch.float64, device=dev)
        Mz_t = torch.as_tensor(m_test[:, 2:3], dtype=torch.float64, device=dev)
        B0_t = torch.zeros((3, 1), dtype=torch.float64, device=dev)
        E_gpu_t, gx_t, gy_t, gz_t = solver.eg_batch(Mx_t, My_t, Mz_t, B0_t)
        E_gpu = float(E_gpu_t[0].item())
        g_gpu = np.column_stack([gx_t[:, 0].cpu().numpy(), gy_t[:, 0].cpu().numpy(), gz_t[:, 0].cpu().numpy()])
        rel_dE = abs(E_gpu - float(E_cpu)) / max(abs(float(E_cpu)), 1.0)
        rel_dG = float(np.linalg.norm(g_gpu - g_cpu)) / max(float(np.linalg.norm(g_cpu)), 1.0)
        parity_info = {"rel_dE": rel_dE, "rel_dG": rel_dG, "precision": precision_eff}
        print(
            f"  [Parity {solver_label} ({precision_eff}) vs CPU FP64 FerroFEM] "
            f"rel_dE={rel_dE:.3e}, rel_dG={rel_dG:.3e}",
            flush=True,
        )

    t_init = time.perf_counter() - t_init0
    alloc_gb, peak_gb = _gpu_vram_info()
    g_bytes = 4 if precision_eff == "mixed" else 8
    gsym_str = (
        "matrix-free (no G_sym)"
        if use_matrix_free
        else f"G_sym={(solver.N**2 * g_bytes / 1024**3):.2f} GB ({'FP32' if precision_eff == 'mixed' else 'FP64'})"
    )
    print(
        f"[Init {name}] {solver_label} ({precision_eff}) | N={solver.N:,}, {gsym_str} | "
        f"init={t_init:.1f}s | VRAM alloc={alloc_gb:.2f} GB, peak={peak_gb:.2f} GB",
        flush=True,
    )

    geom_png = plot_cluster_3d(name, info, out_dir / f"cluster_3d_{name}.png")
    vols_col = solver.vols[:, None]
    v_tot = solver.v_tot
    summary = {
        "name": name,
        "solver": solver_label,
        "precision": precision_eff,
        "geometry": {k: v for k, v in info.items() if k not in ("centers_nm", "diams_nm", "heights_nm", "rotations")},
        "geometry_figure": geom_png,
        "init_s": round(t_init, 2),
        "init_peak_vram_gb": peak_gb,
    }
    if parity_info is not None:
        summary["parity_check"] = parity_info

    def _compute_3axis_loops(step_val_mT: float):
        t_l0 = time.perf_counter()
        axes = np.array([[1.0, 0.02, 0.01], [0.02, 1.0, 0.01], [0.01, 0.02, 1.0]], dtype=np.float64)
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        U_t = torch.as_tensor(axes.T.copy(), dtype=torch.float64, device=dev)

        n_half = int(round(b_max_mT / step_val_mT))
        B_desc = np.linspace(b_max_mT, -b_max_mT, 2 * n_half + 1, dtype=np.float64)
        B_asc = B_desc[::-1].copy()

        Mx = U_t[0:1, :].expand(solver.N, 3).contiguous()
        My = U_t[1:2, :].expand(solver.N, 3).contiguous()
        Mz = U_t[2:3, :].expand(solver.N, 3).contiguous()
        Mx, My, Mz, _ = checked(Mx, My, Mz, U_t * (1.2 * b_max_mT * 1e-3), context="loop_sat", tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)

        ox = torch.tensor([[0.0, 1e-4, 1e-4]], dtype=torch.float64, device=dev)
        oy = torch.tensor([[1e-4, 0.0, 1e-4]], dtype=torch.float64, device=dev)
        oz = torch.tensor([[1e-4, 1e-4, 0.0]], dtype=torch.float64, device=dev)

        M_desc = np.empty((3, len(B_desc)), dtype=np.float64)
        M_asc = np.empty((3, len(B_asc)), dtype=np.float64)

        print(
            f"[Task Loops {name}] 3-axis loops (+/-{b_max_mT:.0f} mT, dB={step_val_mT} mT, {len(B_desc)} pts/branch, tol={tol})",
            flush=True,
        )
        for k, b_mT in enumerate(B_desc):
            Mx, My, Mz, its = checked(Mx + ox, My + oy, Mz + oz, U_t * (float(b_mT) * 1e-3), context=f"loop_down/{k}", tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)
            dot_u = Mx * U_t[0:1, :] + My * U_t[1:2, :] + Mz * U_t[2:3, :]
            M_desc[:, k] = ((vols_col * dot_u).sum(dim=0) / v_tot).cpu().numpy()
            if k == 0 or (k + 1) % 10 == 0 or k == len(B_desc) - 1:
                print(f"  [Loops desc {name}] {k + 1:3d}/{len(B_desc)} (B={b_mT:+6.1f} mT, its={its}) | {time.perf_counter() - t_l0:.1f}s", flush=True)
        for k, b_mT in enumerate(B_asc):
            Mx, My, Mz, its = checked(Mx + ox, My + oy, Mz + oz, U_t * (float(b_mT) * 1e-3), context=f"loop_up/{k}", tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)
            dot_u = Mx * U_t[0:1, :] + My * U_t[1:2, :] + Mz * U_t[2:3, :]
            M_asc[:, k] = ((vols_col * dot_u).sum(dim=0) / v_tot).cpu().numpy()
            if k == 0 or (k + 1) % 10 == 0 or k == len(B_asc) - 1:
                print(f"  [Loops asc  {name}] {k + 1:3d}/{len(B_asc)} (B={b_mT:+6.1f} mT, its={its}) | {time.perf_counter() - t_l0:.1f}s", flush=True)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=210)
        for idx, lbl in enumerate(["X-axis", "Y-axis", "Z-axis"]):
            ax.plot(B_desc, M_desc[idx], lw=1.2, alpha=0.7, label=lbl)
            ax.plot(B_asc, M_asc[idx], lw=1.2, alpha=0.7)
        M_d_avg, M_a_avg = M_desc.mean(axis=0), M_asc.mean(axis=0)
        ax.plot(B_desc, M_d_avg, color="black", lw=2.2, label="3-axis mean")
        ax.plot(B_asc, M_a_avg, color="black", lw=2.2, ls="--")
        ax.axhline(0.0, color="0.75", lw=0.6, ls="--")
        ax.axvline(0.0, color="0.75", lw=0.6, ls="--")
        ax.set_xlabel("Applied field B (mT)")
        ax.set_ylabel(r"$M / M_s$")
        ax.set_title(f"{name}: Coupled {n_plates}-Plate Cluster Hysteresis")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        loop_png = out_dir / f"loops_{name}.png"
        fig.tight_layout()
        fig.savefig(loop_png, bbox_inches="tight")
        plt.close(fig)

        np.savez_compressed(out_dir / f"loops_{name}.npz", B_desc_mT=B_desc, B_asc_mT=B_asc, M_desc=M_desc, M_asc=M_asc)
        info_l = {"wall_s": round(time.perf_counter() - t_l0, 2), "figure": str(loop_png)}
        print(f"[DONE Loops {name}] 3-axis loops in {info_l['wall_s']:.1f}s -> {loop_png.name}", flush=True)
        return B_desc, B_asc, M_d_avg, M_a_avg, info_l

    loop_avg_data = None
    if run_loops:
        B_d_l, B_a_l, M_da_l, M_aa_l, loop_info = _compute_3axis_loops(loop_step_mT)
        summary["loops"] = loop_info
        loop_avg_data = (B_d_l, M_da_l, B_a_l, M_aa_l)

    if run_forc:
        t_f0 = time.perf_counter()
        dirs = _fibonacci_sphere_dirs(n_orient)
        n_orient = len(dirs)

        Ba_min, Ba_max, Bb_max = -150.0, 80.0, 180.0
        if forc_grid == "adaptive":
            loops_npz = out_dir / f"loops_{name}.npz"
            if loop_avg_data is None and loops_npz.exists():
                ld = np.load(loops_npz)
                loop_avg_data = (
                    ld["B_desc_mT"],
                    ld["M_desc"].mean(axis=0),
                    ld["B_asc_mT"],
                    ld["M_asc"].mean(axis=0),
                )
            if loop_avg_data is None:
                print(f"[FORC pre-scan {name}] Running 3-axis loop (dB={min(loop_step_mT, 3.0)} mT) for Zhao (2014) equal-dM grid...", flush=True)
                B_d_l, B_a_l, M_da_l, M_aa_l, loop_info = _compute_3axis_loops(min(loop_step_mT, 3.0))
                summary["loops"] = loop_info
                loop_avg_data = (B_d_l, M_da_l, B_a_l, M_aa_l)
            B_grid = build_adaptive_field_grid(
                loop_avg_data[0], loop_avg_data[1],
                loop_avg_data[2], loop_avg_data[3],
                B_min_mT=Ba_min, B_max_mT=Bb_max,
                n_target=n_adaptive_pts, min_step_mT=min_step_mT, max_step_mT=max_step_mT,
            )
            n_eval = int(round((Bb_max - Ba_min) / eval_step_mT))
            B_unif = Ba_min + np.arange(n_eval + 1, dtype=np.float64) * eval_step_mT
        else:
            n_steps = int(round((Bb_max - Ba_min) / forc_step_mT))
            B_grid = Ba_min + np.arange(n_steps + 1, dtype=np.float64) * forc_step_mT
            B_unif = B_grid

        K = len(B_grid)
        rev_indices = [i for i in range(K) if B_grid[i] <= Ba_max + 1e-9]
        n_revs = len(rev_indices)

        M_sum = np.zeros((K, K), dtype=np.float64)
        M_rem_sum = np.zeros((K, K), dtype=np.float64)
        M_tf_sum = np.zeros((K, K), dtype=np.float64)
        count_grid = np.zeros((K, K), dtype=np.int32)

        ckpt_path = out_dir / f"ckpt_forc_{name}_o{n_orient}.npz"
        sweep_ckpt_path = out_dir / f"ckpt_sweep_{name}_o{n_orient}.npz"
        start_o = 0
        total_evals = 0

        if ckpt_path.exists():
            try:
                ck = np.load(ckpt_path)
                if ck["M_sum"].shape == (K, K) and np.allclose(ck["B_grid_mT"], B_grid) and int(ck["n_nodes"]) == solver.N:
                    M_sum = ck["M_sum"].copy()
                    M_rem_sum = ck["M_rem_sum"].copy()
                    M_tf_sum = ck["M_tf_sum"].copy()
                    count_grid = ck["count_grid"].copy()
                    start_o = int(ck["completed_orients"])
                    total_evals = int(ck["total_evals"])
                    print(f"  [Resume FORC {name}] {start_o}/{n_orient} orientations done ({total_evals} pts)", flush=True)
            except Exception as exc:
                print(f"  [Warn] ignoring unreadable checkpoint {ckpt_path}: {exc}", flush=True)

        max_offset = (K - 1) - rev_indices[0]
        grid_desc = (
            f"equal-dM adaptive ({K} pts, dB in [{min_step_mT},{max_step_mT}] mT -> {eval_step_mT} mT eval)"
            if forc_grid == "adaptive"
            else f"uniform dB={forc_step_mT} mT"
        )
        print(
            f"[Task FORC {name}] {n_orient} dir(s) x {n_revs} FORCs ({grid_desc}, batch={batch_size}, "
            f"xFORC={with_xforc}, precision={precision_eff}, ckpt_every={ckpt_every})",
            flush=True,
        )

        for o_idx in range(start_o, n_orient):
            t_o0 = time.perf_counter()
            u = dirs[o_idx]
            o = np.array([-u[2], 0.3, u[0]], dtype=np.float64)
            o -= np.dot(o, u) * u
            onorm = np.linalg.norm(o)
            if onorm < 1e-8:
                o = np.array([1.0, 0.0, 0.0]) - u[0] * u
                onorm = np.linalg.norm(o)
            o /= onorm
            ox, oy, oz = (1e-4 * o).tolist()
            u_t = torch.as_tensor(u, dtype=torch.float64, device=dev)

            M_loc = np.full((K, K), np.nan, dtype=np.float64)
            M_rem_loc = np.full((K, K), np.nan, dtype=np.float64)
            M_tf_loc = np.full((K, K), np.nan, dtype=np.float64)

            resumed_sweep = False
            start_sweep = 1
            if sweep_ckpt_path.exists():
                try:
                    sck = np.load(sweep_ckpt_path)
                    if (
                        int(sck["o_idx"]) == o_idx
                        and int(sck["n_nodes"]) == solver.N
                        and sck["M_loc"].shape == (K, K)
                        and sck["cur_x"].shape == (solver.N, n_revs)
                        and np.allclose(sck["B_grid_mT"], B_grid)
                    ):
                        M_loc = sck["M_loc"].copy()
                        M_rem_loc = sck["M_rem_loc"].copy()
                        M_tf_loc = sck["M_tf_loc"].copy()
                        cur_x = torch.as_tensor(np.ascontiguousarray(sck["cur_x"]), dtype=torch.float64, device=dev)
                        cur_y = torch.as_tensor(np.ascontiguousarray(sck["cur_y"]), dtype=torch.float64, device=dev)
                        cur_z = torch.as_tensor(np.ascontiguousarray(sck["cur_z"]), dtype=torch.float64, device=dev)
                        done_s = int(sck["completed_sweep"])
                        total_evals = max(total_evals, int(sck["total_evals"]))
                        start_sweep = done_s + 1
                        resumed_sweep = True
                        print(
                            f"  [Resume sweep {name} o{o_idx + 1}/{n_orient}] "
                            f"loaded sweep {done_s}/{max_offset} -> resuming at sweep {start_sweep}",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"  [Warn] ignoring unreadable sweep checkpoint {sweep_ckpt_path}: {exc}", flush=True)

            if not resumed_sweep:
                Mx = torch.full((solver.N, 1), u[0], dtype=torch.float64, device=dev)
                My = torch.full((solver.N, 1), u[1], dtype=torch.float64, device=dev)
                Mz = torch.full((solver.N, 1), u[2], dtype=torch.float64, device=dev)
                Mx, My, Mz, _ = checked(Mx, My, Mz, ((b_max_mT * 1e-3) * u_t)[:, None], context=f"sat/{o_idx}", tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)
                total_evals += 1

                rev_x = torch.empty((solver.N, n_revs), dtype=torch.float64, device=dev)
                rev_y = torch.empty((solver.N, n_revs), dtype=torch.float64, device=dev)
                rev_z = torch.empty((solver.N, n_revs), dtype=torch.float64, device=dev)
                rev_pos = {gi: rp for rp, gi in enumerate(rev_indices)}

                for i in range(K - 1, -1, -1):
                    bv = ((float(B_grid[i]) * 1e-3) * u_t)[:, None]
                    Mx, My, Mz, its = checked(Mx + ox, My + oy, Mz + oz, bv, context=f"down/{o_idx}/{i}", tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)
                    total_evals += 1
                    if i in rev_pos:
                        rp = rev_pos[i]
                        rev_x[:, rp], rev_y[:, rp], rev_z[:, rp] = Mx[:, 0], My[:, 0], Mz[:, 0]
                        M_loc[i, i] = float(((vols_col * (u_t[0] * Mx + u_t[1] * My + u_t[2] * Mz)).sum() / v_tot).cpu())
                    step_d = K - i
                    if step_d == 1 or step_d % 10 == 0 or i == 0:
                        print(f"  [{name} o{o_idx + 1}/{n_orient}] desc {step_d:2d}/{K} (B={B_grid[i]:+6.1f} mT, its={its}) | elapsed {(time.perf_counter() - t_o0)/60:.1f} min", flush=True)

                if with_xforc:
                    for c0 in range(0, n_revs, batch_size):
                        chunk = list(range(c0, min(c0 + batch_size, n_revs)))
                        idx_t = torch.as_tensor(chunk, dtype=torch.long, device=dev)
                        bv_c = u_t[:, None] * (torch.as_tensor([B_grid[rev_indices[r]] for r in chunk], dtype=torch.float64, device=dev)[None, :] * 1e-3)
                        b0_c = torch.zeros_like(bv_c)
                        rx, ry, rz, _ = checked(rev_x[:, idx_t] + ox, rev_y[:, idx_t] + oy, rev_z[:, idx_t] + oz, b0_c, context=f"xdiag_rem/{o_idx}", ids=chunk, tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)
                        m_rem = ((vols_col * (u_t[0] * rx + u_t[1] * ry + u_t[2] * rz)).sum(dim=0) / v_tot).cpu().numpy()
                        tx, ty, tz, _ = checked(rx + ox, ry + oy, rz + oz, bv_c, context=f"xdiag_tf/{o_idx}", ids=chunk, tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)
                        m_tf = ((vols_col * (u_t[0] * tx + u_t[1] * ty + u_t[2] * tz)).sum(dim=0) / v_tot).cpu().numpy()
                        for kl, rp in enumerate(chunk):
                            ig = rev_indices[rp]
                            M_rem_loc[ig, ig] = float(m_rem[kl])
                            M_tf_loc[ig, ig] = float(m_tf[kl])
                        total_evals += 2 * len(chunk)
                    print(f"  [{name} o{o_idx + 1}/{n_orient}] diag xFORC ({n_revs} pts batched) done | elapsed {(time.perf_counter() - t_o0)/60:.1f} min", flush=True)

                cur_x, cur_y, cur_z = rev_x, rev_y, rev_z
                if ckpt_every > 0:
                    _atomic_savez(
                        sweep_ckpt_path,
                        compressed=False,
                        o_idx=np.int32(o_idx),
                        completed_sweep=np.int32(0),
                        B_grid_mT=B_grid,
                        n_nodes=np.int32(solver.N),
                        M_loc=M_loc,
                        M_rem_loc=M_rem_loc,
                        M_tf_loc=M_tf_loc,
                        cur_x=cur_x.cpu().numpy().astype(np.float32),
                        cur_y=cur_y.cpu().numpy().astype(np.float32),
                        cur_z=cur_z.cpu().numpy().astype(np.float32),
                        total_evals=np.int64(total_evals),
                    )

            t_sw0 = time.perf_counter()
            log_every = max(1, min(5, ckpt_every if ckpt_every > 0 else 5))
            for s in range(start_sweep, max_offset + 1):
                active = [r for r in range(n_revs) if rev_indices[r] + s < K]
                if not active:
                    break
                for c0 in range(0, len(active), batch_size):
                    chunk = active[c0 : c0 + batch_size]
                    idx_t = torch.as_tensor(chunk, dtype=torch.long, device=dev)
                    j_list = [rev_indices[r] + s for r in chunk]
                    bv_c = u_t[:, None] * (torch.as_tensor([B_grid[j] for j in j_list], dtype=torch.float64, device=dev)[None, :] * 1e-3)
                    nx, ny, nz, _ = checked(
                        cur_x[:, idx_t] + ox, cur_y[:, idx_t] + oy, cur_z[:, idx_t] + oz,
                        bv_c, context=f"up/{o_idx}/{s}", ids=chunk, tol=tol, maxit=maxit, tol_mode="rms",
                        max_alpha=max_alpha,
                    )
                    cur_x[:, idx_t], cur_y[:, idx_t], cur_z[:, idx_t] = nx, ny, nz
                    m_proj = ((vols_col * (u_t[0] * nx + u_t[1] * ny + u_t[2] * nz)).sum(dim=0) / v_tot).cpu().numpy()
                    for kl, rp in enumerate(chunk):
                        M_loc[rev_indices[rp], j_list[kl]] = float(m_proj[kl])
                    total_evals += len(chunk)

                    if with_xforc:
                        b0_c = torch.zeros_like(bv_c)
                        rx, ry, rz, _ = checked(nx + ox, ny + oy, nz + oz, b0_c, context=f"xrem/{o_idx}/{s}", ids=chunk, tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)
                        m_rem = ((vols_col * (u_t[0] * rx + u_t[1] * ry + u_t[2] * rz)).sum(dim=0) / v_tot).cpu().numpy()
                        tx, ty, tz, _ = checked(rx + ox, ry + oy, rz + oz, bv_c, context=f"xtf/{o_idx}/{s}", ids=chunk, tol=tol, maxit=maxit, tol_mode="rms", max_alpha=max_alpha)
                        m_tf = ((vols_col * (u_t[0] * tx + u_t[1] * ty + u_t[2] * tz)).sum(dim=0) / v_tot).cpu().numpy()
                        for kl, rp in enumerate(chunk):
                            ig, jg = rev_indices[rp], j_list[kl]
                            M_rem_loc[ig, jg] = float(m_rem[kl])
                            M_tf_loc[ig, jg] = float(m_tf[kl])
                        total_evals += 2 * len(chunk)

                did_ckpt = False
                if ckpt_every > 0 and s % ckpt_every == 0 and s < max_offset:
                    _atomic_savez(
                        sweep_ckpt_path,
                        compressed=False,
                        o_idx=np.int32(o_idx),
                        completed_sweep=np.int32(s),
                        B_grid_mT=B_grid,
                        n_nodes=np.int32(solver.N),
                        M_loc=M_loc,
                        M_rem_loc=M_rem_loc,
                        M_tf_loc=M_tf_loc,
                        cur_x=cur_x.cpu().numpy().astype(np.float32),
                        cur_y=cur_y.cpu().numpy().astype(np.float32),
                        cur_z=cur_z.cpu().numpy().astype(np.float32),
                        total_evals=np.int64(total_evals),
                    )
                    did_ckpt = True

                if s == start_sweep or s % log_every == 0 or did_ckpt or s == max_offset:
                    done_this_run = s - start_sweep + 1
                    sec_per_sw = (time.perf_counter() - t_sw0) / max(done_this_run, 1)
                    eta_sw_m = sec_per_sw * (max_offset - s) / 60.0
                    ck_tag = " [sweep ckpt saved]" if did_ckpt else ""
                    print(
                        f"  [{name} o{o_idx + 1}/{n_orient}] sweep {s:2d}/{max_offset} | "
                        f"elapsed {(time.perf_counter() - t_o0)/60:.1f} min ({sec_per_sw:.1f}s/sw, orient ETA {eta_sw_m:.1f} min){ck_tag}",
                        flush=True,
                    )

            _atomic_savez(out_dir / f"orientation_{o_idx:03d}.npz",compressed=True,
                          field_mT=B_grid, direction=u, M=M_loc)
            valid_m = np.isfinite(M_loc)
            M_sum[valid_m] += M_loc[valid_m]
            count_grid[valid_m] += 1
            if with_xforc:
                M_rem_sum[valid_m] += M_rem_loc[valid_m]
                M_tf_sum[valid_m] += M_tf_loc[valid_m]

            _atomic_savez(
                ckpt_path,
                compressed=True,
                B_grid_mT=B_grid, M_sum=M_sum, M_rem_sum=M_rem_sum, M_tf_sum=M_tf_sum,
                count_grid=count_grid, completed_orients=np.int32(o_idx + 1),
                total_evals=np.int64(total_evals), n_nodes=np.int32(solver.N),
            )
            if sweep_ckpt_path.exists():
                sweep_ckpt_path.unlink()
            dt_o = (time.perf_counter() - t_o0) / 60.0
            eta_m = dt_o * (n_orient - o_idx - 1)
            _, pk = _gpu_vram_info()
            print(
                f"  [FORC {o_idx + 1:2d}/{n_orient}] orient done in {dt_o:.1f} min | "
                f"VRAM={pk:.2f} GB | ETA {eta_m:.1f} min [ckpt saved]",
                flush=True,
            )

        M_grid_irreg = np.full((K, K), np.nan, dtype=np.float64)
        mask = count_grid > 0
        M_grid_irreg[mask] = M_sum[mask] / count_grid[mask]

        if forc_grid == "adaptive":
            M_grid = resample_irregular_forc_to_uniform(B_grid, M_grid_irreg, B_unif)
        else:
            M_grid = M_grid_irreg

        save_npz = dict(
            B_grid_mT=B_unif,
            M_grid=M_grid,
            B_irreg_mT=B_grid,
            M_grid_irreg=M_grid_irreg,
            rev_indices=np.asarray(rev_indices),
            dirs=dirs,
        )
        if with_xforc:
            M_rem_irreg = np.full((K, K), np.nan, dtype=np.float64)
            M_tf_irreg = np.full((K, K), np.nan, dtype=np.float64)
            M_rem_irreg[mask] = M_rem_sum[mask] / count_grid[mask]
            M_tf_irreg[mask] = M_tf_sum[mask] / count_grid[mask]
            if forc_grid == "adaptive":
                M_rem_grid = resample_irregular_forc_to_uniform(B_grid, M_rem_irreg, B_unif)
                M_tf_grid = resample_irregular_forc_to_uniform(B_grid, M_tf_irreg, B_unif)
            else:
                M_rem_grid = M_rem_irreg
                M_tf_grid = M_tf_irreg
            M_i_grid = M_grid - M_rem_grid
            M_t_grid = M_grid - M_tf_grid
            save_npz.update(M_rem_grid=M_rem_grid, M_i_grid=M_i_grid, M_tf_grid=M_tf_grid, M_t_grid=M_t_grid)

        if ckpt_path.exists():
            ckpt_path.unlink()
        npz_path = out_dir / f"forc_{name}_o{n_orient}.npz"
        np.savez_compressed(npz_path, **save_npz)

        figs = {}
        for sf in sf_list:
            figs[f"FORC_SF{sf}"] = plot_forc_3panel(f"{name} ({n_orient} dirs)", B_unif, M_grid, sf=sf, out_png=out_dir / f"forc_{name}_o{n_orient}_SF{sf}.png")
            if with_xforc:
                figs[f"xFORC_SF{sf}"] = plot_xforc_comparison(
                    f"{name} ({n_orient} dirs)",
                    B_unif,
                    {"FORC": M_grid, "remFORC": M_rem_grid, "iFORC": M_i_grid, "tfFORC": M_tf_grid, "tFORC": M_t_grid},
                    sf=sf,
                    out_png=out_dir / f"xforc_{name}_o{n_orient}_SF{sf}.png",
                )

        _, pk = _gpu_vram_info()
        summary["forc"] = {
            "wall_s": round(time.perf_counter() - t_f0, 2),
            "forc_grid": forc_grid,
            "n_orient": int(n_orient),
            "n_reversals": int(n_revs),
            "eval_step_mT": float(eval_step_mT if forc_grid == "adaptive" else forc_step_mT),
            "with_xforc": bool(with_xforc),
            "total_relaxations": int(total_evals),
            "peak_vram_gb": pk,
            "npz": str(npz_path),
            "figures": figs,
        }
        print(f"[DONE FORC {name}] {n_orient} dir(s) x {n_revs} FORCs in {summary['forc']['wall_s'] / 60.0:.1f} min | PEAK VRAM={pk:.2f} GB", flush=True)

    del solver
    _free_mem(reset_peak=True)
    summary.update(validation=checked.stats(),settings=config,checked_dir=str(out_dir))
    return summary


def main():
    ap = argparse.ArgumentParser(description="3D Chaotic Stacked Plate Magnetite Cluster (GJK Zero-Overlap + GPU Loop & FORC)")
    ap.add_argument(
        "--preset",
        default="cluster30_t4",
        choices=[
            "cluster24_t4",
            "cluster30_t4",
            "cluster40_t4",
            "cluster45_a100",
            "cluster100_t4",
            "cluster150_a100",
            "cluster200_a100",
            "cluster250_a100",
        ],
    )
    ap.add_argument("--shape", default="hex", choices=["hex", "disk"])
    ap.add_argument("--min-gap-nm", type=float, default=6.0)
    ap.add_argument("--flatten-bias", type=float, default=0.25, help="0=isotropic 3D chaos; >0 biases toward SEM bedding")
    ap.add_argument("--b-max-mT", type=float, default=250.0)
    ap.add_argument("--loop-step-mT", type=float, default=5.0)
    ap.add_argument("--forc-step-mT", type=float, default=6.0, help="Uniform step if --forc-grid uniform")
    ap.add_argument("--forc-grid", default="adaptive", choices=["adaptive", "irregular", "uniform"], help="Zhao (2014) equal-dM adaptive or uniform")
    ap.add_argument("--n-adaptive-pts", type=int, default=60)
    ap.add_argument("--min-step-mT", type=float, default=2.0)
    ap.add_argument("--max-step-mT", type=float, default=12.0)
    ap.add_argument("--eval-step-mT", type=float, default=2.0)
    ap.add_argument("--n-orient", type=int, default=1, help="Number of 3D field orientations to average (e.g. 8 or 12 for smooth Fig. 5a)")
    ap.add_argument("--with-xforc", action="store_true", help="Also compute remFORC, iFORC, tfFORC, and tFORC (~2x compute)")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--max-alpha", type=float, default=2.0)
    ap.add_argument("--maxit", type=int, default=800)
    ap.add_argument("--sf", default="3,4")
    ap.add_argument("--ckpt-every", type=int, default=5, help="Save intra-orientation sweep checkpoint every N sweeps")
    ap.add_argument("--gpu-greens-max-n", type=int, default=0)
    ap.add_argument("--solver", default="auto", choices=["auto", "greens", "matrix_free"])
    ap.add_argument("--precision", default="auto", choices=["auto", "fp64", "mixed"], help="auto: mixed (FP32 G_sym) on T4/L4/RTX, fp64 on V100/A100/H100")
    ap.add_argument("--verify-parity", action="store_true", help="Verify GPU eg_batch against CPU FerroFEM.eg before running")
    ap.add_argument("--run-loops", action="store_true")
    ap.add_argument("--run-forc", action="store_true")
    ap.add_argument("--out-dir", default="plate_cluster_results")
    args = ap.parse_args()

    presets = {
        "cluster24_t4": (24, (180.0, 250.0), (35.0, 48.0), 8, 3),
        "cluster30_t4": (30, (180.0, 250.0), (35.0, 48.0), 8, 3),
        "cluster40_t4": (40, (180.0, 250.0), (35.0, 48.0), 7, 3),
        "cluster45_a100": (45, (260.0, 420.0), (38.0, 55.0), 10, 4),
        "cluster100_t4": (100, (180.0, 250.0), (35.0, 48.0), 6, 3),
        "cluster150_a100": (150, (240.0, 380.0), (38.0, 55.0), 8, 3),
        "cluster200_a100": (200, (180.0, 250.0), (35.0, 48.0), 5, 3),
        "cluster250_a100": (250, (240.0, 380.0), (38.0, 55.0), 8, 3),
    }
    n_plates, d_rng, h_rng, n_rad, n_z = presets[args.preset]
    sf_list = [int(x.strip()) for x in args.sf.split(",") if x.strip()]
    out_dir = Path(args.out_dir)

    res = run_cluster_suite(
        name=args.preset,
        n_plates=n_plates,
        d_range_nm=d_rng,
        h_range_nm=h_rng,
        n_rad=n_rad,
        n_z=n_z,
        shape=args.shape,
        min_gap_nm=args.min_gap_nm,
        flatten_bias=args.flatten_bias,
        b_max_mT=args.b_max_mT,
        loop_step_mT=args.loop_step_mT,
        forc_step_mT=args.forc_step_mT,
        forc_grid=args.forc_grid,
        n_adaptive_pts=args.n_adaptive_pts,
        min_step_mT=args.min_step_mT,
        max_step_mT=args.max_step_mT,
        eval_step_mT=args.eval_step_mT,
        n_orient=args.n_orient,
        with_xforc=args.with_xforc,
        batch_size=args.batch_size,
        tol=args.tol,
        maxit=args.maxit,
        max_alpha=args.max_alpha,
        sf_list=sf_list,
        run_loops=args.run_loops,
        run_forc=args.run_forc,
        device_str="auto",
        gpu_greens_max_n=args.gpu_greens_max_n,
        solver_mode=args.solver,
        precision=args.precision,
        verify_parity=args.verify_parity,
        ckpt_every=args.ckpt_every,
        out_dir=out_dir,
    )
    summary_path = Path(res["checked_dir"]) / f"summary_{args.preset}.json"
    summary_path.write_text(json.dumps(res, indent=2))
    print(f"\nALL RESULTS SAVED -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
