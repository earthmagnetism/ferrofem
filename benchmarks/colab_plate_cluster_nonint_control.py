#!/usr/bin/env python3
"""Matched non-interacting control for a 30-platelet magnetite FORC simulation.

The control retains particle sizes, orientations, crystal axes and field
directions from the interacting calculation. A block-diagonal Green operator
removes interparticle magnetostatic coupling. Each platelet and field history
has its own step size, line search and convergence check.

Outputs:
  - `forc_cluster30_nonint_o4.npz` (volume-weighted ensemble + all 30 per-plate FORC matrices)
  - `forc_cluster30_nonint_o4_SF{4,6}.png` (3-panel non-interacting control FORCs)
  - `Fig_Cluster30_Int_vs_NonInt_SF{4,6}.{png,pdf}` (2x3 publication comparison: Non-Int, Int, Delta-rho, SymLog, Bu profile)
  - `cluster30_interaction_comparison.md` (quantitative broadening & shift table)
  - `summary_cluster30_nonint_control.json`
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch

from ferrofem import has_cuda, magnetite
from ferrofem.multigrain import BlockDiagonalNonIntGPUSolver
from ferrofem.mesh import build_tet_mesh
from benchmarks.colab_plate_cluster import (
    build_chaotic_plate_cluster,
    compute_forc_distribution,
    resample_irregular_forc_to_uniform,
    _atomic_savez,
    _free_mem,
    _gpu_vram_info,
)


def extract_cluster30_plates(
    n_plates: int = 30,
    d_range_nm: tuple[float, float] = (180.0, 250.0),
    h_range_nm: tuple[float, float] = (35.0, 48.0),
    n_rad: int = 8,
    n_z: int = 3,
    shape: str = "hex",
    min_gap_nm: float = 6.0,
    flatten_bias: float = 0.25,
    seed: int = 202612,
):
    """Build cluster30_t4 and split into its exact 30 isolated plate meshes + crystal rotations."""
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
    assert mesh.n_nodes % n_plates == 0, f"Unexpected node count {mesh.n_nodes} for {n_plates} plates"
    assert mesh.n_tets % n_plates == 0, f"Unexpected tet count {mesh.n_tets} for {n_plates} plates"
    n_per = mesh.n_nodes // n_plates
    t_per = mesh.n_tets // n_plates

    plate_meshes = []
    plate_vols = np.empty(n_plates, dtype=np.float64)
    plate_rots = []

    for p in range(n_plates):
        i0, i1 = p * n_per, (p + 1) * n_per
        t0, t1 = p * t_per, (p + 1) * t_per
        coords_p = mesh.coords[i0:i1].copy()
        coords_p -= coords_p.mean(axis=0, keepdims=True)
        tets_p = mesh.tets[t0:t1].copy() - i0
        pmesh = build_tet_mesh(coords_p, tets_p)
        plate_meshes.append(pmesh)
        plate_vols[p] = float(pmesh.total_volume)
        plate_rots.append(info["rotations"][p].astype(np.float64))

    rel_vol_err = abs(float(plate_vols.sum()) - float(mesh.total_volume)) / max(float(mesh.total_volume), 1e-30)
    assert rel_vol_err < 1e-12, f"Volume mismatch after plate split: {rel_vol_err:.3e}"
    return plate_meshes, plate_vols, plate_rots, info


def _diag_hysteresis_metrics(B_unif: np.ndarray, M_grid: np.ndarray) -> dict:
    """Extract major descending-branch Mrs/Ms and coercivity Bc from the FORC diagonal."""
    diag = np.diag(M_grid)
    valid = np.isfinite(diag)
    b = B_unif[valid]
    m = diag[valid]
    mrs_ms = float(np.interp(0.0, b, m))
    bc_mT = None
    for k in range(len(b) - 1):
        if m[k] <= 0.0 <= m[k + 1] and m[k + 1] > m[k]:
            t = (0.0 - m[k]) / (m[k + 1] - m[k])
            b_cross = b[k] + t * (b[k + 1] - b[k])
            bc_mT = round(abs(float(b_cross)), 2)
            break
    return {"Mrs_Ms_diag": round(mrs_ms, 4), "Bc_diag_mT": bc_mT}


def compute_forc_metrics(B_unif: np.ndarray, M_grid: np.ndarray, sf: int) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Compute quantitative FORC peak, Bu shift, Bu broadening (sigma & FWHM), and Bc statistics."""
    rho, Bc, Bu = compute_forc_distribution(B_unif, M_grid, sf=sf)
    fin_mask = np.isfinite(rho)
    fin = rho[fin_mask]
    rho_max = float(np.max(fin)) if fin.size else 0.0
    rho_min = float(np.min(fin)) if fin.size else 0.0
    pi, pj = np.unravel_index(int(np.nanargmax(rho)), rho.shape)
    peak_Bc = float(Bc[pi, pj])
    peak_Bu = float(Bu[pi, pj])

    ridge = fin_mask & (Bc >= 5.0) & (rho >= 0.10 * rho_max)
    if np.any(ridge):
        w = rho[ridge]
        w_sum = float(np.sum(w))
        bu_mean = float(np.sum(w * Bu[ridge]) / w_sum)
        bu_std = float(math.sqrt(np.sum(w * (Bu[ridge] - bu_mean) ** 2) / w_sum))
        bu_rms0 = float(math.sqrt(np.sum(w * (Bu[ridge] ** 2)) / w_sum))
        bc_mean = float(np.sum(w * Bc[ridge]) / w_sum)
    else:
        bu_mean = bu_std = bu_rms0 = bc_mean = float("nan")

    bu_bins = np.linspace(-80.0, 80.0, 81)
    bu_centers = 0.5 * (bu_bins[:-1] + bu_bins[1:])
    prof = np.zeros_like(bu_centers)
    roi = fin_mask & (Bc >= 10.0) & (Bc <= 80.0)
    for k in range(len(bu_centers)):
        m_k = roi & (Bu >= bu_bins[k]) & (Bu < bu_bins[k + 1])
        if np.any(m_k):
            prof[k] = float(np.mean(rho[m_k]))
    p_max = float(np.max(prof)) if prof.size else 0.0
    fwhm_bu = None
    if p_max > 0.0:
        above = np.where(prof >= 0.5 * p_max)[0]
        if above.size >= 2:
            fwhm_bu = round(float(bu_centers[above[-1]] - bu_centers[above[0]]), 2)

    metrics = {
        "sf": int(sf),
        "rho_max": round(rho_max, 6),
        "rho_min": round(rho_min, 6),
        "neg_to_pos_ratio": round(abs(rho_min) / max(rho_max, 1e-12), 4),
        "peak_Bc_mT": round(peak_Bc, 2),
        "peak_Bu_mT": round(peak_Bu, 2),
        "ridge_mean_Bc_mT": round(bc_mean, 2),
        "ridge_mean_Bu_mT": round(bu_mean, 2),
        "ridge_sigma_Bu_mT": round(bu_std, 2),
        "ridge_rms_Bu_mT": round(bu_rms0, 2),
        "profile_FWHM_Bu_mT": fwhm_bu,
    }
    metrics.update(_diag_hysteresis_metrics(B_unif, M_grid))
    return metrics, rho, Bc, Bu


def plot_control_3panel(
    B_unif: np.ndarray,
    M_grid: np.ndarray,
    n_revs: int,
    n_orient: int,
    sf: int,
    out_png: Path,
) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, SymLogNorm

    metrics, rho, Bc, Bu = compute_forc_metrics(B_unif, M_grid, sf=sf)
    vmax = max(abs(metrics["rho_max"]), abs(metrics["rho_min"]), 1e-12)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=220)
    K = len(B_unif)
    cmap_c = plt.get_cmap("viridis")
    valid_rows = [i for i in range(K) if np.any(np.isfinite(M_grid[i, i:]))]
    step_plot = max(1, len(valid_rows) // 60)
    for rank_i, i in enumerate(valid_rows[::step_plot]):
        row = M_grid[i, i:]
        mask = np.isfinite(row)
        if np.count_nonzero(mask) < 2:
            continue
        ax1.plot(
            B_unif[i:][mask], row[mask],
            color=cmap_c(rank_i / max(len(valid_rows[::step_plot]) - 1, 1)),
            lw=0.85, alpha=0.82,
        )
    diag = np.diag(M_grid)
    dmask = np.isfinite(diag)
    if np.any(dmask):
        ax1.plot(B_unif[dmask], diag[dmask], color="black", lw=1.7, label="Major descending")
    ax1.axhline(0.0, color="0.75", lw=0.6, ls="--")
    ax1.axvline(0.0, color="0.75", lw=0.6, ls="--")
    ax1.set_xlabel(r"$B_b$ (mT)")
    ax1.set_ylabel(r"$M / M_s$")
    ax1.set_ylim(-1.08, 1.08)
    ax1.set_title(f"Non-Interacting 30-Plate Control ({n_orient} dirs)\n{n_revs} adaptive FORCs -> 2 mT grid")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, alpha=0.25)

    rho_m = np.ma.masked_invalid(rho)
    pcm = ax2.pcolormesh(
        Bc, Bu, rho_m, cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), shading="auto",
    )
    ax2.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.65)
    ax2.set_xlabel(r"$B_c$ (mT)")
    ax2.set_ylabel(r"$B_u$ (mT)")
    ax2.set_xlim(0.0, 140.0)
    ax2.set_ylim(-100.0, 100.0)
    ax2.set_title(f"Linear FORC (SF={sf}, peak=({metrics['peak_Bc_mT']}, {metrics['peak_Bu_mT']}) mT)")
    ax2.grid(True, alpha=0.25)
    fig.colorbar(pcm, ax=ax2, pad=0.02, label=r"$\rho$ (mT$^{-2}$)")

    lt = max(0.04 * vmax, 1e-12)
    pcm3 = ax3.pcolormesh(
        Bc, Bu, rho_m, cmap="RdBu_r",
        norm=SymLogNorm(linthresh=lt, vmin=-vmax, vmax=vmax), shading="auto",
    )
    ax3.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.65)
    ax3.set_xlabel(r"$B_c$ (mT)")
    ax3.set_ylabel(r"$B_u$ (mT)")
    ax3.set_xlim(0.0, 140.0)
    ax3.set_ylim(-100.0, 100.0)
    ax3.set_title(f"SymLog FORC (SF={sf})")
    ax3.grid(True, alpha=0.25)
    fig.colorbar(pcm3, ax=ax3, pad=0.02, label=r"$\rho$ SymLog")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    metrics["figure"] = str(out_png)
    return metrics


def plot_side_by_side_comparison(
    B_unif: np.ndarray,
    M_int: np.ndarray,
    M_nonint: np.ndarray,
    n_revs: int,
    n_orient: int,
    sf: int,
    out_stem: Path,
) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, SymLogNorm

    m_non, rho_non, Bc, Bu = compute_forc_metrics(B_unif, M_nonint, sf=sf)
    m_int, rho_int, _, _ = compute_forc_metrics(B_unif, M_int, sf=sf)
    rho_diff = rho_int - rho_non

    fin_both = np.concatenate([rho_non[np.isfinite(rho_non)], rho_int[np.isfinite(rho_int)]])
    vmax_shared = max(float(np.max(np.abs(fin_both))) if fin_both.size else 1e-12, 1e-12)
    fin_diff = rho_diff[np.isfinite(rho_diff)]
    vmax_diff = max(float(np.max(np.abs(fin_diff))) if fin_diff.size else 1e-12, 1e-12)

    valid_both = np.isfinite(rho_non) & np.isfinite(rho_int)
    rel_l2_diff = float(
        np.linalg.norm(rho_diff[valid_both]) / max(np.linalg.norm(rho_non[valid_both]), 1e-30)
    )

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4), dpi=300)
    norm_lin = TwoSlopeNorm(vmin=-vmax_shared, vcenter=0.0, vmax=vmax_shared)
    norm_diff = TwoSlopeNorm(vmin=-vmax_diff, vcenter=0.0, vmax=vmax_diff)
    norm_sym = SymLogNorm(linthresh=max(0.04 * vmax_shared, 1e-12), vmin=-vmax_shared, vmax=vmax_shared)

    xlim = (0.0, 140.0)
    ylim = (-100.0, 100.0)

    def _style_forc(ax, title: str):
        ax.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.65)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"$B_c$ (mT)", fontsize=10)
        ax.set_ylabel(r"$B_u$ (mT)", fontsize=10)
        ax.set_title(title, fontsize=10.2)
        ax.grid(True, alpha=0.22)

    p00 = axes[0, 0].pcolormesh(Bc, Bu, np.ma.masked_invalid(rho_non), cmap="RdBu_r", norm=norm_lin, shading="auto")
    _style_forc(
        axes[0, 0],
        f"(a) Non-Interacting Control (Linear, SF={sf})\n"
        f"peak=({m_non['peak_Bc_mT']}, {m_non['peak_Bu_mT']}) mT | $\\sigma_{{Bu}}$={m_non['ridge_sigma_Bu_mT']} mT",
    )
    fig.colorbar(p00, ax=axes[0, 0], pad=0.02, label=r"$\rho$ (mT$^{-2}$)")

    p01 = axes[0, 1].pcolormesh(Bc, Bu, np.ma.masked_invalid(rho_int), cmap="RdBu_r", norm=norm_lin, shading="auto")
    _style_forc(
        axes[0, 1],
        f"(b) Interacting 30-Plate Cluster (Linear, SF={sf})\n"
        f"peak=({m_int['peak_Bc_mT']}, {m_int['peak_Bu_mT']}) mT | $\\sigma_{{Bu}}$={m_int['ridge_sigma_Bu_mT']} mT",
    )
    fig.colorbar(p01, ax=axes[0, 1], pad=0.02, label=r"$\rho$ (mT$^{-2}$)")

    p02 = axes[0, 2].pcolormesh(Bc, Bu, np.ma.masked_invalid(rho_diff), cmap="RdBu_r", norm=norm_diff, shading="auto")
    _style_forc(
        axes[0, 2],
        f"(c) Interaction Difference $\\Delta\\rho = \\rho_{{\\mathrm{{int}}}} - \\rho_{{\\mathrm{{non}}}}$\n"
        f"rel. $L_2$ shift = {100.0 * rel_l2_diff:.1f}%",
    )
    fig.colorbar(p02, ax=axes[0, 2], pad=0.02, label=r"$\Delta\rho$ (mT$^{-2}$)")

    p10 = axes[1, 0].pcolormesh(Bc, Bu, np.ma.masked_invalid(rho_non), cmap="RdBu_r", norm=norm_sym, shading="auto")
    _style_forc(axes[1, 0], f"(d) Non-Interacting Control (SymLog, SF={sf})")
    fig.colorbar(p10, ax=axes[1, 0], pad=0.02, label=r"$\rho$ SymLog")

    p11 = axes[1, 1].pcolormesh(Bc, Bu, np.ma.masked_invalid(rho_int), cmap="RdBu_r", norm=norm_sym, shading="auto")
    _style_forc(axes[1, 1], f"(e) Interacting 30-Plate Cluster (SymLog, SF={sf})")
    fig.colorbar(p11, ax=axes[1, 1], pad=0.02, label=r"$\rho$ SymLog")

    ax_p = axes[1, 2]
    bu_bins = np.linspace(-80.0, 80.0, 81)
    bu_c = 0.5 * (bu_bins[:-1] + bu_bins[1:])
    prof_non = np.full_like(bu_c, np.nan)
    prof_int = np.full_like(bu_c, np.nan)
    roi = (Bc >= 10.0) & (Bc <= 80.0)
    for k in range(len(bu_c)):
        m_n = roi & np.isfinite(rho_non) & (Bu >= bu_bins[k]) & (Bu < bu_bins[k + 1])
        m_i = roi & np.isfinite(rho_int) & (Bu >= bu_bins[k]) & (Bu < bu_bins[k + 1])
        if np.any(m_n):
            prof_non[k] = float(np.mean(rho_non[m_n]))
        if np.any(m_i):
            prof_int[k] = float(np.mean(rho_int[m_i]))

    ax_p.plot(bu_c, prof_non * 1e4, color="#1f77b4", lw=2.0, ls="--", label="Non-Interacting (30 isolated plates)")
    ax_p.plot(bu_c, prof_int * 1e4, color="#d62728", lw=2.2, label="Interacting 3D Cluster (min gap 6 nm)")
    ax_p.axvline(0.0, color="k", lw=0.8, ls=":", alpha=0.7)
    ax_p.axhline(0.0, color="0.6", lw=0.7, ls="-", alpha=0.6)
    ax_p.set_xlabel(r"Interaction field $B_u$ (mT)", fontsize=10)
    ax_p.set_ylabel(r"Mean $\rho$ over $B_c \in [10, 80]$ mT ($10^{-4}$ mT$^{-2}$)", fontsize=9.5)
    ax_p.set_title(
        f"(f) $B_u$ Broadening & Shift Profile (SF={sf})\n"
        f"$\\langle B_u \\rangle$: {m_non['ridge_mean_Bu_mT']:+.1f} $\\to$ {m_int['ridge_mean_Bu_mT']:+.1f} mT",
        fontsize=10.0,
    )
    ax_p.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax_p.grid(True, alpha=0.25)

    fig.suptitle(
        f"30-Plate Hexagonal Magnetite Cluster (20 °C, $K_1+K_2$): Interacting vs. Non-Interacting FORC\n"
        f"{n_revs} Zhao (2014) adaptive reversal curves (2 mT eval grid), {n_orient} Fibonacci 3D orientations, SF={sf}",
        fontsize=12.0,
        y=1.01,
    )
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "sf": int(sf),
        "non_interacting": m_non,
        "interacting": m_int,
        "rel_l2_rho_diff": round(rel_l2_diff, 4),
        "delta_sigma_Bu_mT": round(m_int["ridge_sigma_Bu_mT"] - m_non["ridge_sigma_Bu_mT"], 2),
        "delta_mean_Bu_mT": round(m_int["ridge_mean_Bu_mT"] - m_non["ridge_mean_Bu_mT"], 2),
        "delta_peak_Bc_mT": round(m_int["peak_Bc_mT"] - m_non["peak_Bc_mT"], 2),
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
    }


def write_comparison_markdown(summary: dict, md_path: Path) -> None:
    lines = [
        "# 30-Plate Magnetite Cluster — Interacting vs. Non-Interacting FORC Comparison",
        "",
        f"- **Geometry**: 30 hexagonal magnetite platelets (`D=180-250 nm`, `h=35-48 nm`, `N=26,040` total / `868` per plate, `min_gap=6 nm`, `f_V=4.11%`, `0` overlaps)",
        f"- **Protocol**: {summary['n_reversals']} Zhao (2014) adaptive reversal curves (`2 mT` eval grid), {summary['n_orient']} Fibonacci 3D field orientations, `magnetite(20.0)` ($K_1 + K_2$)",
        f"- **Non-Interacting Control Solver**: `BlockDiagonalNonIntGPUSolver` (`{summary['precision']}`, parity `rel_dE={summary['parity_check']['max_rel_dE']:.2e}`, `rel_dG={summary['parity_check']['max_rel_dG']:.2e}`)",
        f"- **Non-Interacting Control Runtime**: `{summary['wall_s']:.1f} s` (`{summary['wall_s']/60.0:.2f} min`) on `{summary['gpu_name']}` (peak VRAM `{summary['peak_vram_gb']:.2f} GB`)",
        "",
        "| SF | Regime | Peak $(B_c, B_u)$ (mT) | $\\rho_{\\max}$ | $\\rho_{\\min}$ | $|\\rho_{\\min}|/\\rho_{\\max}$ | $\\langle B_u \\rangle$ (mT) | $\\sigma_{B_u}$ (mT) | FWHM $B_u$ (mT) | $M_{rs}/M_s$ (diag) | $B_c$ (diag, mT) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, comp in summary["comparisons"].items():
        sf = comp["sf"]
        for label, m in [("Non-Interacting Control", comp["non_interacting"]), ("Interacting 3D Cluster", comp["interacting"])]:
            fwhm_s = f"{m['profile_FWHM_Bu_mT']}" if m["profile_FWHM_Bu_mT"] is not None else "N/A"
            bc_d_s = f"{m['Bc_diag_mT']}" if m["Bc_diag_mT"] is not None else "N/A"
            lines.append(
                f"| {sf} | {label} | ({m['peak_Bc_mT']}, {m['peak_Bu_mT']}) | {m['rho_max']:.6f} | {m['rho_min']:.6f} | "
                f"{m['neg_to_pos_ratio']:.3f} | {m['ridge_mean_Bu_mT']:+.2f} | {m['ridge_sigma_Bu_mT']:.2f} | {fwhm_s} | "
                f"{m['Mrs_Ms_diag']:.4f} | {bc_d_s} |"
            )
    lines.append("")
    for key, comp in summary["comparisons"].items():
        lines.append(
            f"- **{key} Interaction Shift**: $\\Delta \\sigma_{{B_u}} = {comp['delta_sigma_Bu_mT']:+.2f}$ mT, "
            f"$\\Delta \\langle B_u \\rangle = {comp['delta_mean_Bu_mT']:+.2f}$ mT, "
            f"$\\Delta B_c^{{\\mathrm{{peak}}}} = {comp['delta_peak_Bc_mT']:+.2f}$ mT, "
            f"relative $L_2(\\Delta\\rho) = {100.0 * comp['rel_l2_rho_diff']:.1f}\\%$."
        )
    md_path.write_text("\n".join(lines) + "\n")


def _build_orth_perturbations(dirs: np.ndarray) -> np.ndarray:
    perts = np.empty_like(dirs, dtype=np.float64)
    for idx, u in enumerate(dirs):
        o = np.array([-u[2], 0.3, u[0]], dtype=np.float64)
        o -= np.dot(o, u) * u
        onorm = np.linalg.norm(o)
        if onorm < 1e-8:
            o = np.array([1.0, 0.0, 0.0]) - u[0] * u
            onorm = np.linalg.norm(o)
        perts[idx] = 1e-4 * (o / onorm)
    return perts


def main():
    ap = argparse.ArgumentParser(description="Fast Block-Diagonal 30-Plate Non-Interacting Control FORC + Comparison")
    ap.add_argument(
        "--interacting-npz",
        default="benchmarks/mumag/forc_v3_colab/FORC_v3/9c331f44a581/coupled/checked_68e57889c1486126d7db/forc_cluster30_t4_o4.npz",
        help="Path to completed interacting cluster30_t4 FORC .npz (auto-falls back to bundled data/ copy)",
    )
    ap.add_argument("--out-dir", default="results/plate_cluster_30_nonint_control")
    ap.add_argument("--b-max-mT", type=float, default=250.0)
    ap.add_argument("--batch-size", type=int, default=192, help="Max curves per GPU batch across all 4 orientations")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--maxit", type=int, default=800)
    ap.add_argument("--max-alpha", type=float, default=2.0)
    ap.add_argument("--precision", default="auto", choices=["auto", "mixed", "fp64"])
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--sf", default="4,6")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    int_npz = Path(args.interacting_npz)
    if not int_npz.exists():
        bundled = Path(__file__).resolve().parent.parent / "data" / "forc_cluster30_t4_o4.npz"
        if bundled.exists():
            print(f"[Info] {int_npz} not found; using bundled copy -> {bundled}", flush=True)
            int_npz = bundled
        else:
            raise FileNotFoundError(f"Interacting FORC .npz not found at {int_npz} or {bundled}")

    d_int = np.load(int_npz)
    B_unif = d_int["B_grid_mT"].astype(np.float64)
    B_irreg = d_int["B_irreg_mT"].astype(np.float64)
    M_int_grid = d_int["M_grid"].astype(np.float64)
    rev_indices = [int(x) for x in d_int["rev_indices"]]
    dirs = d_int["dirs"].astype(np.float64)
    K = len(B_irreg)
    n_revs = len(rev_indices)
    n_orient = len(dirs)
    max_offset = (K - 1) - rev_indices[0]
    rev_pos = {gi: rp for rp, gi in enumerate(rev_indices)}

    use_cuda = has_cuda()
    dev = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    _free_mem(reset_peak=True)

    print("=" * 74, flush=True)
    print(f"30-Plate Non-Interacting Control FORC (Block-Diagonal Parallel GPU)", flush=True)
    print(f"GPU: {gpu_name} | precision={args.precision} | matched npz: {int_npz}", flush=True)
    print(f"Grid: K={K} adaptive pts, {n_revs} revs -> {len(B_unif)} eval pts, {n_orient} orientations (ALL 30 plates x 4 dirs in parallel)", flush=True)
    print("=" * 74, flush=True)

    t_init0 = time.perf_counter()
    plate_meshes, plate_vols, plate_rots, info = extract_cluster30_plates()
    P = len(plate_meshes)
    solver = BlockDiagonalNonIntGPUSolver(plate_meshes, plate_rots, dev, precision=args.precision)
    from benchmarks.forc_guard import CheckedSweep, fingerprint
    verifier = solver if solver.precision=='fp64' else BlockDiagonalNonIntGPUSolver(
        plate_meshes,plate_rots,dev,precision='fp64')
    config=dict(protocol=3,material=magnetite(20.),precision=solver.precision,tol=args.tol,
                maxit=args.maxit,max_alpha=args.max_alpha,batch=args.batch_size,b_max=args.b_max_mT)
    out_dir=out_dir/('checked_'+fingerprint(config,plate_vols,plate_rots,B_irreg,dirs,rev_indices,
                                            M_int_grid,*[p.coords for p in plate_meshes]))
    checked=CheckedSweep(solver,verifier,out_dir)
    print('Checked output:',out_dir,flush=True)
    parity = solver.verify_parity()
    init_s = time.perf_counter() - t_init0
    alloc_gb, peak_gb = _gpu_vram_info()
    print(
        f"[Init] BlockDiagonalNonIntGPUSolver ({solver.precision}) | P={P} x Np={solver.Np} (N={solver.N_tot:,}) | "
        f"parity rel_dE={parity['max_rel_dE']:.2e}, rel_dG={parity['max_rel_dG']:.2e} | "
        f"init={init_s:.1f}s | VRAM={alloc_gb:.2f} GB (peak {peak_gb:.2f} GB)",
        flush=True,
    )

    dirs_t = torch.as_tensor(dirs, dtype=torch.float64, device=dev)              # (O, 3)
    perts_t = torch.as_tensor(_build_orth_perturbations(dirs), dtype=torch.float64, device=dev)  # (O, 3)
    vols_3d = solver.vols[:, :, None]   # (P, Np, 1)
    v_plate_2d = solver.v_plate[:, None]  # (P, 1)

    def _proj_m(Mx, My, Mz, o_ids_t: torch.Tensor) -> np.ndarray:
        """Return (P, B) projected magnetization along dirs[o_ids_t]."""
        u_b = dirs_t[o_ids_t]  # (B, 3)
        dot = Mx * u_b[:, 0][None, None, :] + My * u_b[:, 1][None, None, :] + Mz * u_b[:, 2][None, None, :]
        return ((vols_3d * dot).sum(dim=1) / v_plate_2d).cpu().numpy()

    # Sweep-level checkpoint (clean fresh run if none exists)
    sweep_ckpt = out_dir / f"ckpt_nonint_blockdiag_o{n_orient}.npz"
    M_plates_orient = np.full((P, n_orient, K, K), np.nan, dtype=np.float64)
    # State tensor layout for all (o_idx, rp) pairs flattened as col = o_idx * n_revs + rp
    n_tot_revs = n_orient * n_revs
    col_o = np.repeat(np.arange(n_orient, dtype=np.int64), n_revs)
    col_rp = np.tile(np.arange(n_revs, dtype=np.int64), n_orient)
    col_o_t = torch.as_tensor(col_o, dtype=torch.long, device=dev)

    t0 = time.perf_counter()
    start_sweep = 1
    resumed = False

    if sweep_ckpt.exists():
        try:
            ck = np.load(sweep_ckpt)
            if ck["M_plates_orient"].shape == (P, n_orient, K, K) and np.allclose(ck["B_irreg_mT"], B_irreg):
                M_plates_orient = ck["M_plates_orient"].copy()
                cur_x = torch.as_tensor(np.ascontiguousarray(ck["cur_x"]), dtype=torch.float64, device=dev)
                cur_y = torch.as_tensor(np.ascontiguousarray(ck["cur_y"]), dtype=torch.float64, device=dev)
                cur_z = torch.as_tensor(np.ascontiguousarray(ck["cur_z"]), dtype=torch.float64, device=dev)
                done_s = int(ck["completed_sweep"])
                start_sweep = done_s + 1
                resumed = True
                print(f"[Resume] Loaded sweep {done_s}/{max_offset} from {sweep_ckpt.name} -> resuming at sweep {start_sweep}", flush=True)
        except Exception as exc:
            print(f"[Warn] Ignoring unreadable checkpoint {sweep_ckpt}: {exc}", flush=True)

    if not resumed:
        # 1. Saturate all 30 plates x 4 orientations simultaneously (1 call, B=4)
        o_all_t = torch.arange(n_orient, dtype=torch.long, device=dev)
        Mx = dirs_t[:, 0][None, None, :].expand(P, solver.Np, n_orient).contiguous()
        My = dirs_t[:, 1][None, None, :].expand(P, solver.Np, n_orient).contiguous()
        Mz = dirs_t[:, 2][None, None, :].expand(P, solver.Np, n_orient).contiguous()
        B_sat = (args.b_max_mT * 1e-3) * dirs_t.T  # (3, O)
        Mx, My, Mz, _ = checked(Mx, My, Mz, B_sat, context="sat", tol=args.tol, maxit=args.maxit, max_alpha=args.max_alpha)

        rev_x = torch.empty((P, solver.Np, n_tot_revs), dtype=torch.float64, device=dev)
        rev_y = torch.empty((P, solver.Np, n_tot_revs), dtype=torch.float64, device=dev)
        rev_z = torch.empty((P, solver.Np, n_tot_revs), dtype=torch.float64, device=dev)

        ox_d = perts_t[:, 0][None, None, :]
        oy_d = perts_t[:, 1][None, None, :]
        oz_d = perts_t[:, 2][None, None, :]

        # 2. Descending branch across all 30 plates x 4 orientations simultaneously (K calls, B=4)
        for i in range(K - 1, -1, -1):
            bv = (float(B_irreg[i]) * 1e-3) * dirs_t.T
            Mx, My, Mz, _ = checked(
                Mx + ox_d, My + oy_d, Mz + oz_d, bv,
                context=f"down/{i}", tol=args.tol, maxit=args.maxit, max_alpha=args.max_alpha,
            )
            if i in rev_pos:
                rp = rev_pos[i]
                m_diag = _proj_m(Mx, My, Mz, o_all_t)  # (P, O)
                for o_idx in range(n_orient):
                    c = o_idx * n_revs + rp
                    rev_x[:, :, c] = Mx[:, :, o_idx]
                    rev_y[:, :, c] = My[:, :, o_idx]
                    rev_z[:, :, c] = Mz[:, :, o_idx]
                    M_plates_orient[:, o_idx, i, i] = m_diag[:, o_idx]
            step_d = K - i
            if step_d == 1 or step_d % 10 == 0 or i == 0:
                print(
                    f"  [Desc 30x4] {step_d:2d}/{K} (B={B_irreg[i]:+6.1f} mT) | elapsed {(time.perf_counter() - t0):.1f}s",
                    flush=True,
                )

        cur_x, cur_y, cur_z = rev_x, rev_y, rev_z
        if args.ckpt_every > 0:
            _atomic_savez(
                sweep_ckpt,
                compressed=False,
                B_irreg_mT=B_irreg,
                completed_sweep=np.int32(0),
                M_plates_orient=M_plates_orient,
                cur_x=cur_x.cpu().numpy().astype(np.float32),
                cur_y=cur_y.cpu().numpy().astype(np.float32),
                cur_z=cur_z.cpu().numpy().astype(np.float32),
            )

    # 3. Ascending FORC sweeps across all 30 plates x 4 orientations x active reversals simultaneously!
    t_sw0 = time.perf_counter()
    for s in range(start_sweep, max_offset + 1):
        active_cols = [c for c in range(n_tot_revs) if rev_indices[int(col_rp[c])] + s < K]
        if not active_cols:
            break
        for c0 in range(0, len(active_cols), args.batch_size):
            chunk = active_cols[c0 : c0 + args.batch_size]
            idx_t = torch.as_tensor(chunk, dtype=torch.long, device=dev)
            o_sub_t = col_o_t[idx_t]
            j_list = [rev_indices[int(col_rp[c])] + s for c in chunk]
            b_vals_t = torch.as_tensor([B_irreg[j] for j in j_list], dtype=torch.float64, device=dev) * 1e-3
            bv_c = dirs_t[o_sub_t].T * b_vals_t[None, :]  # (3, B_chunk)

            ox_c = perts_t[o_sub_t, 0][None, None, :]
            oy_c = perts_t[o_sub_t, 1][None, None, :]
            oz_c = perts_t[o_sub_t, 2][None, None, :]

            nx, ny, nz, _ = checked(
                cur_x[:, :, idx_t] + ox_c,
                cur_y[:, :, idx_t] + oy_c,
                cur_z[:, :, idx_t] + oz_c,
                bv_c,
                context=f"up/{s}", ids=chunk, tol=args.tol,
                maxit=args.maxit,
                max_alpha=args.max_alpha,
            )
            cur_x[:, :, idx_t] = nx
            cur_y[:, :, idx_t] = ny
            cur_z[:, :, idx_t] = nz
            m_proj = _proj_m(nx, ny, nz, o_sub_t)  # (P, B_chunk)
            for kl, c in enumerate(chunk):
                o_i = int(col_o[c])
                r_i = rev_indices[int(col_rp[c])]
                M_plates_orient[:, o_i, r_i, j_list[kl]] = m_proj[:, kl]

        did_ckpt = False
        if args.ckpt_every > 0 and s % args.ckpt_every == 0 and s < max_offset:
            _atomic_savez(
                sweep_ckpt,
                compressed=False,
                B_irreg_mT=B_irreg,
                completed_sweep=np.int32(s),
                M_plates_orient=M_plates_orient,
                cur_x=cur_x.cpu().numpy().astype(np.float32),
                cur_y=cur_y.cpu().numpy().astype(np.float32),
                cur_z=cur_z.cpu().numpy().astype(np.float32),
            )
            did_ckpt = True

        if s == start_sweep or s % 5 == 0 or did_ckpt or s == max_offset:
            done_this = s - start_sweep + 1
            sec_per_sw = (time.perf_counter() - t_sw0) / max(done_this, 1)
            eta_m = sec_per_sw * (max_offset - s) / 60.0
            _, pk = _gpu_vram_info()
            ck_tag = " [ckpt saved]" if did_ckpt else ""
            print(
                f"  [Sweep 30x4] {s:2d}/{max_offset} | elapsed {(time.perf_counter() - t0)/60:.1f} min "
                f"({sec_per_sw:.1f}s/sw, ETA {eta_m:.1f} min) | VRAM={pk:.2f} GB{ck_tag}",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    _, peak_vram_gb = _gpu_vram_info()

    # Orientation-average each plate, then volume-weighted ensemble average across all 30 plates
    M_plates_irreg = np.nanmean(M_plates_orient, axis=1)  # (P, K, K)
    weights = plate_vols / np.sum(plate_vols)
    M_nonint_irreg = np.tensordot(weights, M_plates_irreg, axes=(0, 0))
    M_nonint_grid = resample_irregular_forc_to_uniform(B_irreg, M_nonint_irreg, B_unif)

    out_npz = out_dir / f"forc_cluster30_nonint_o{n_orient}.npz"
    np.savez_compressed(
        out_npz,
        B_grid_mT=B_unif,
        M_grid=M_nonint_grid,
        B_irreg_mT=B_irreg,
        M_grid_irreg=M_nonint_irreg,
        rev_indices=np.asarray(rev_indices),
        dirs=dirs,
        plate_vols=plate_vols,
        M_plates_irreg=M_plates_irreg, M_plates_orient=M_plates_orient,
    )
    if sweep_ckpt.exists():
        sweep_ckpt.unlink()

    sf_list = [int(x.strip()) for x in args.sf.split(",") if x.strip()]
    control_figs = {}
    comparisons = {}
    for sf in sf_list:
        control_figs[f"FORC_SF{sf}"] = plot_control_3panel(
            B_unif, M_nonint_grid, n_revs=n_revs, n_orient=n_orient, sf=sf,
            out_png=out_dir / f"forc_cluster30_nonint_o{n_orient}_SF{sf}.png",
        )
        comparisons[f"SF{sf}"] = plot_side_by_side_comparison(
            B_unif, M_int_grid, M_nonint_grid, n_revs=n_revs, n_orient=n_orient, sf=sf,
            out_stem=out_dir / f"Fig_Cluster30_Int_vs_NonInt_SF{sf}",
        )

    summary = {
        "validation": checked.stats(), "settings": config,
        "name": "cluster30_nonint_control",
        "solver": "BlockDiagonalNonIntGPUSolver",
        "matched_interacting_npz": str(int_npz),
        "gpu_name": gpu_name,
        "precision": solver.precision,
        "parity_check": parity,
        "init_s": round(init_s, 2),
        "n_plates": int(P),
        "n_nodes_per_plate": int(solver.Np),
        "n_orient": int(n_orient),
        "n_reversals": int(n_revs),
        "wall_s": round(wall_s, 2),
        "peak_vram_gb": peak_vram_gb,
        "output_npz": str(out_npz),
        "control_figures": control_figs,
        "comparisons": comparisons,
    }
    summary_path = out_dir / "summary_cluster30_nonint_control.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    md_path = out_dir / "cluster30_interaction_comparison.md"
    write_comparison_markdown(summary, md_path)

    print("\n" + "=" * 74, flush=True)
    print(f"DONE in {wall_s:.1f}s ({wall_s / 60.0:.2f} min) | PEAK VRAM={peak_vram_gb:.2f} GB", flush=True)
    print(f"Summary -> {summary_path}", flush=True)
    print(f"Table   -> {md_path}", flush=True)
    for sf in sf_list:
        print(f"Figure  -> {out_dir / f'Fig_Cluster30_Int_vs_NonInt_SF{sf}.png'}", flush=True)
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
