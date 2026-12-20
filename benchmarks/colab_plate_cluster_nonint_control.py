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
from scipy import sparse
import torch

from ferrofem import (
    make_model,
    has_cuda,
    recommended_gpu_precision,
    normalize,
    magnetite,
)
from ferrofem.gpu import _scipy_csr_to_torch_csr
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


class BlockDiagonalNonIntGPUSolver:
    """Simultaneous 30-plate GPU solver with strictly ZERO inter-plate magnetostatic coupling.

    - Stacks all P isolated plates' exact Green's operators into `G_blocks` of shape (P, Np, Np)
      and evaluates all P demag potentials in a single `torch.bmm` call.
    - Stacks all P sparse FEM operators (K_ex, Dx, Dy, Dz, DxT, DyT, DzT) as block-diagonal CSR
      matrices of size (P*Np, P*Np) so exchange & divergence run in one sparse.mm call.
    - Vectorizes cubic K1+K2 anisotropy across all P plates in one fused tensor op (zero Python loop).
    - Tracks **independent per-plate** energy E[p, b], RMS gradient gn[p, b], BB step alpha[p, b],
      line-search mask bad[p, b], and frozen converged mask so every plate follows the exact same
      trajectory as solving it in complete isolation.
    """

    def __init__(
        self,
        plate_meshes: list,
        plate_rots: list[np.ndarray],
        device: torch.device,
        precision: str = "auto",
    ):
        self.device = device
        if precision == "auto":
            precision = recommended_gpu_precision(device)
        if precision not in ("fp64", "mixed"):
            raise ValueError(f"Unsupported precision={precision!r}")
        self.precision = precision
        self._gemm_dtype = torch.float32 if precision == "mixed" else torch.float64
        self._ls_rel_tol = 5e-6 if precision == "mixed" else 1e-12
        self._ls_min_alpha = 1e-9 if precision == "mixed" else 1e-12
        if precision == "mixed" and device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False

        self.P = len(plate_meshes)
        self.Np = int(plate_meshes[0].n_nodes)
        assert all(pm.n_nodes == self.Np for pm in plate_meshes), "All plates must share node count Np"
        self.N_tot = self.P * self.Np

        base_mat = magnetite(20.0)
        self.K1 = float(base_mat["K1"])
        self.K2 = float(base_mat.get("K2", 0.0))

        K_list, Dx_list, Dy_list, Dz_list = [], [], [], []
        DxT_list, DyT_list, DzT_list = [], [], []
        G_list, mu_list, vol_list = [], [], []
        self._parity_refs = []

        for p in range(self.P):
            mat_p = dict(base_mat)
            mat_p["crystal_R"] = plate_rots[p]
            model = make_model(
                plate_meshes[p],
                mat_p,
                device=("cuda" if device.type == "cuda" else "cpu"),
                use_demag=True,
                demag_backend="hybrid",
                gpu_greens_max_n=1,
            )
            if p == 0:
                self.kT = float(model.kT)
                self.c_demag = float(model.c_demag)
            if p in (0, self.P - 1):
                rng_p = np.random.default_rng(12345 + p)
                m_ref = normalize(rng_p.standard_normal((self.Np, 3)))
                E_ref, g_ref = model.eg(m_ref, in_kT=True)
                self._parity_refs.append((p, m_ref, float(E_ref), g_ref))

            K_list.append(model.K_ex.tocsr())
            dem = model.demag
            Dx_list.append(dem.Dx.tocsr())
            Dy_list.append(dem.Dy.tocsr())
            Dz_list.append(dem.Dz.tocsr())
            DxT_list.append(dem.DxT.tocsr())
            DyT_list.append(dem.DyT.tocsr())
            DzT_list.append(dem.DzT.tocsr())
            G_sym = dem.get_greens_sym()
            G_list.append(G_sym.astype(np.float32 if precision == "mixed" else np.float64, copy=False))
            mu_list.append(model.mu_node.astype(np.float64))
            vol_list.append(model.mesh.node_vols.astype(np.float64))
            del model

        self.K_ex = _scipy_csr_to_torch_csr(sparse.block_diag(K_list, format="csr"), device)
        self.Dx = _scipy_csr_to_torch_csr(sparse.block_diag(Dx_list, format="csr"), device)
        self.Dy = _scipy_csr_to_torch_csr(sparse.block_diag(Dy_list, format="csr"), device)
        self.Dz = _scipy_csr_to_torch_csr(sparse.block_diag(Dz_list, format="csr"), device)
        self.DxT = _scipy_csr_to_torch_csr(sparse.block_diag(DxT_list, format="csr"), device)
        self.DyT = _scipy_csr_to_torch_csr(sparse.block_diag(DyT_list, format="csr"), device)
        self.DzT = _scipy_csr_to_torch_csr(sparse.block_diag(DzT_list, format="csr"), device)

        self.G_blocks = torch.as_tensor(np.ascontiguousarray(np.stack(G_list, axis=0)), dtype=self._gemm_dtype, device=device)
        del G_list
        self.mu_node = torch.as_tensor(np.ascontiguousarray(np.stack(mu_list, axis=0)), dtype=torch.float64, device=device)  # (P, Np)
        self.vols = torch.as_tensor(np.ascontiguousarray(np.stack(vol_list, axis=0)), dtype=torch.float64, device=device)      # (P, Np)
        self.v_plate = self.vols.sum(dim=1)  # (P,)
        self.R = torch.as_tensor(np.ascontiguousarray(np.stack(plate_rots, axis=0)), dtype=torch.float64, device=device)       # (P, 3, 3)

    def verify_parity(self) -> dict:
        """Compare batched GPU eg_batch against isolated single-plate CPU FP64 FerroFEM.eg."""
        max_dE = 0.0
        max_dG = 0.0
        Mx = torch.zeros((self.P, self.Np, 1), dtype=torch.float64, device=self.device)
        My = torch.zeros((self.P, self.Np, 1), dtype=torch.float64, device=self.device)
        Mz = torch.ones((self.P, self.Np, 1), dtype=torch.float64, device=self.device)
        for p, m_ref, _, _ in self._parity_refs:
            Mx[p, :, 0] = torch.as_tensor(m_ref[:, 0], dtype=torch.float64, device=self.device)
            My[p, :, 0] = torch.as_tensor(m_ref[:, 1], dtype=torch.float64, device=self.device)
            Mz[p, :, 0] = torch.as_tensor(m_ref[:, 2], dtype=torch.float64, device=self.device)
        B0 = torch.zeros((3, 1), dtype=torch.float64, device=self.device)
        E_gpu, Gx_gpu, Gy_gpu, Gz_gpu = self.eg_batch(Mx, My, Mz, B0)
        for p, _, E_ref, g_ref in self._parity_refs:
            e_g = float(E_gpu[p, 0].item())
            g_g = np.column_stack([
                Gx_gpu[p, :, 0].cpu().numpy(),
                Gy_gpu[p, :, 0].cpu().numpy(),
                Gz_gpu[p, :, 0].cpu().numpy(),
            ])
            max_dE = max(max_dE, abs(e_g - E_ref) / max(abs(E_ref), 1.0))
            max_dG = max(max_dG, float(np.linalg.norm(g_g - g_ref)) / max(float(np.linalg.norm(g_ref)), 1.0))
        self._parity_refs = []
        return {"max_rel_dE": max_dE, "max_rel_dG": max_dG, "precision": self.precision}

    def eg_batch(self, Mx: torch.Tensor, My: torch.Tensor, Mz: torch.Tensor, B_vec: torch.Tensor):
        """Compute exact per-plate (E (P, B), Gx, Gy, Gz (P, Np, B)) simultaneously."""
        P, Np, B = Mx.shape
        with torch.no_grad():
            mx_f = Mx.reshape(self.N_tot, B)
            my_f = My.reshape(self.N_tot, B)
            mz_f = Mz.reshape(self.N_tot, B)

            Kx = torch.sparse.mm(self.K_ex, mx_f).reshape(P, Np, B)
            Ky = torch.sparse.mm(self.K_ex, my_f).reshape(P, Np, B)
            Kz = torch.sparse.mm(self.K_ex, mz_f).reshape(P, Np, B)
            E = (Mx * Kx + My * Ky + Mz * Kz).sum(dim=1)  # (P, B)
            Gx = 2.0 * Kx
            Gy = 2.0 * Ky
            Gz = 2.0 * Kz

            # Strictly block-diagonal demag via single torch.bmm (zero cross-plate coupling!)
            rhs_f = torch.sparse.mm(self.Dx, mx_f) + torch.sparse.mm(self.Dy, my_f) + torch.sparse.mm(self.Dz, mz_f)
            rhs = rhs_f.reshape(P, Np, B)
            if self._gemm_dtype == torch.float32:
                s_col = rhs.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)  # (P, 1, B)
                u = torch.bmm(self.G_blocks, (rhs / s_col).to(torch.float32)).to(torch.float64) * s_col
            else:
                u = torch.bmm(self.G_blocks, rhs)
            u_f = u.reshape(self.N_tot, B)
            Ax = torch.sparse.mm(self.DxT, u_f).reshape(P, Np, B)
            Ay = torch.sparse.mm(self.DyT, u_f).reshape(P, Np, B)
            Az = torch.sparse.mm(self.DzT, u_f).reshape(P, Np, B)
            E = E + (0.5 * self.c_demag) * (Mx * Ax + My * Ay + Mz * Az).sum(dim=1)
            Gx = Gx + self.c_demag * Ax
            Gy = Gy + self.c_demag * Ay
            Gz = Gz + self.c_demag * Az

            # Vectorized cubic K1 + K2 anisotropy across all P plates
            R = self.R  # (P, 3, 3)
            x = Mx * R[:, 0:1, 0:1] + My * R[:, 1:2, 0:1] + Mz * R[:, 2:3, 0:1]
            y = Mx * R[:, 0:1, 1:2] + My * R[:, 1:2, 1:2] + Mz * R[:, 2:3, 1:2]
            z = Mx * R[:, 0:1, 2:3] + My * R[:, 1:2, 2:3] + Mz * R[:, 2:3, 2:3]
            x2, y2, z2 = x * x, y * y, z * z
            V_b = self.vols[:, :, None]  # (P, Np, 1)

            w1 = self.K1 * V_b
            E = E + (w1 * (x2 * y2 + y2 * z2 + z2 * x2)).sum(dim=1)
            w1_2 = 2.0 * w1
            gx_c = w1_2 * x * (y2 + z2)
            gy_c = w1_2 * y * (z2 + x2)
            gz_c = w1_2 * z * (x2 + y2)

            if self.K2 != 0.0:
                w2 = self.K2 * V_b
                E = E + (w2 * (x2 * y2 * z2)).sum(dim=1)
                w2_2 = 2.0 * w2
                gx_c = gx_c + w2_2 * x * y2 * z2
                gy_c = gy_c + w2_2 * y * z2 * x2
                gz_c = gz_c + w2_2 * z * x2 * y2

            Gx = Gx + gx_c * R[:, 0:1, 0:1] + gy_c * R[:, 0:1, 1:2] + gz_c * R[:, 0:1, 2:3]
            Gy = Gy + gx_c * R[:, 1:2, 0:1] + gy_c * R[:, 1:2, 1:2] + gz_c * R[:, 1:2, 2:3]
            Gz = Gz + gx_c * R[:, 2:3, 0:1] + gy_c * R[:, 2:3, 1:2] + gz_c * R[:, 2:3, 2:3]

            # Zeeman energy: B_vec is (3, B)
            mu = -self.mu_node[:, :, None]
            gzx = mu * B_vec[0:1, :][None, :, :]
            gzy = mu * B_vec[1:2, :][None, :, :]
            gzz = mu * B_vec[2:3, :][None, :, :]
            E = E + (Mx * gzx + My * gzy + Mz * gzz).sum(dim=1)
            Gx = Gx + gzx
            Gy = Gy + gzy
            Gz = Gz + gzz

            inv_kT = 1.0 / self.kT
            return E * inv_kT, Gx * inv_kT, Gy * inv_kT, Gz * inv_kT

    def relax_batch(
        self,
        Mx: torch.Tensor,
        My: torch.Tensor,
        Mz: torch.Tensor,
        B_vec: torch.Tensor,
        tol: float = 1e-3,
        maxit: int = 800,
        max_alpha: float = 2.0,
        iteration_counts=None,
    ):
        """Per-plate independent Riemannian BB descent with per-column dynamic compaction."""
        scale = 1.0 / math.sqrt(float(self.Np))
        with torch.no_grad():
            B_tot = Mx.shape[2]
            inv_n = torch.rsqrt((Mx * Mx + My * My + Mz * Mz).clamp_min(1e-30))
            out_x = (Mx * inv_n).clone()
            out_y = (My * inv_n).clone()
            out_z = (Mz * inv_n).clone()

            if iteration_counts is not None:
                if iteration_counts.shape != (self.P, B_tot):
                    raise ValueError("Expected one iteration counter per plate and column")
                iteration_counts.zero_()
            active_cols = torch.arange(B_tot, device=self.device, dtype=torch.long)
            mx, my, mz = out_x, out_y, out_z
            bv = B_vec

            E, gx, gy, gz = self.eg_batch(mx, my, mz, bv)
            dot = gx * mx + gy * my + gz * mz
            gtx = gx - dot * mx
            gty = gy - dot * my
            gtz = gz - dot * mz
            alpha = torch.full((self.P, B_tot), 1e-3, dtype=torch.float64, device=self.device)
            # Track which (p, col) pairs are still active (once converged, freeze permanently!)
            still_active = torch.ones((self.P, B_tot), dtype=torch.bool, device=self.device)

            total_iters_sum = 0
            for _ in range(maxit):
                gn = torch.sqrt((gtx * gtx + gty * gty + gtz * gtz).sum(dim=1)) * scale  # (P, B_cur)
                still_active = still_active & (gn >= tol)
                keep_col = still_active.any(dim=0)  # (B_cur,)
                if not bool(keep_col.any()):
                    break

                if not bool(keep_col.all()):
                    done_col = ~keep_col
                    done_ids = active_cols[done_col]
                    out_x[:, :, done_ids] = mx[:, :, done_col]
                    out_y[:, :, done_ids] = my[:, :, done_col]
                    out_z[:, :, done_ids] = mz[:, :, done_col]

                    active_cols = active_cols[keep_col]
                    mx = mx[:, :, keep_col].contiguous()
                    my = my[:, :, keep_col].contiguous()
                    mz = mz[:, :, keep_col].contiguous()
                    bv = bv[:, keep_col].contiguous()
                    E = E[:, keep_col].contiguous()
                    gtx = gtx[:, :, keep_col].contiguous()
                    gty = gty[:, :, keep_col].contiguous()
                    gtz = gtz[:, :, keep_col].contiguous()
                    alpha = alpha[:, keep_col].contiguous()
                    still_active = still_active[:, keep_col].contiguous()

                if iteration_counts is not None:
                    iteration_counts[:, active_cols] += still_active.long()
                total_iters_sum += int(still_active.sum().item())

                act_3d = still_active[:, None, :]
                a_3d = torch.where(still_active, alpha, torch.zeros_like(alpha))[:, None, :]
                tx = mx - a_3d * gtx
                ty = my - a_3d * gty
                tz = mz - a_3d * gtz
                inv_n = torch.rsqrt((tx * tx + ty * ty + tz * tz).clamp_min(1e-30))
                mnx = torch.where(act_3d, tx * inv_n, mx)
                mny = torch.where(act_3d, ty * inv_n, my)
                mnz = torch.where(act_3d, tz * inv_n, mz)

                En, gnx, gny, gnz = self.eg_batch(mnx, mny, mnz, bv)
                bad = still_active & (En > E + self._ls_rel_tol * E.abs()) & (alpha > self._ls_min_alpha)

                ls_tries = 0
                while bool(bad.any()) and ls_tries < 14:
                    ls_tries += 1
                    bad_col = bad.any(dim=0)
                    alpha = torch.where(bad, alpha * 0.5, alpha)

                    bad_sub = bad[:, bad_col]
                    a_sub = torch.where(bad_sub, alpha[:, bad_col], torch.zeros_like(alpha[:, bad_col]))[:, None, :]
                    tx_s = mx[:, :, bad_col] - a_sub * gtx[:, :, bad_col]
                    ty_s = my[:, :, bad_col] - a_sub * gty[:, :, bad_col]
                    tz_s = mz[:, :, bad_col] - a_sub * gtz[:, :, bad_col]
                    inv_ns = torch.rsqrt((tx_s * tx_s + ty_s * ty_s + tz_s * tz_s).clamp_min(1e-30))
                    bad_sub_3d = bad_sub[:, None, :]
                    mnx_s = torch.where(bad_sub_3d, tx_s * inv_ns, mnx[:, :, bad_col])
                    mny_s = torch.where(bad_sub_3d, ty_s * inv_ns, mny[:, :, bad_col])
                    mnz_s = torch.where(bad_sub_3d, tz_s * inv_ns, mnz[:, :, bad_col])

                    En_s, gnx_s, gny_s, gnz_s = self.eg_batch(mnx_s, mny_s, mnz_s, bv[:, bad_col])
                    mnx[:, :, bad_col] = torch.where(bad_sub_3d, mnx_s, mnx[:, :, bad_col])
                    mny[:, :, bad_col] = torch.where(bad_sub_3d, mny_s, mny[:, :, bad_col])
                    mnz[:, :, bad_col] = torch.where(bad_sub_3d, mnz_s, mnz[:, :, bad_col])
                    En[:, bad_col] = torch.where(bad_sub, En_s, En[:, bad_col])
                    gnx[:, :, bad_col] = torch.where(bad_sub_3d, gnx_s, gnx[:, :, bad_col])
                    gny[:, :, bad_col] = torch.where(bad_sub_3d, gny_s, gny[:, :, bad_col])
                    gnz[:, :, bad_col] = torch.where(bad_sub_3d, gnz_s, gnz[:, :, bad_col])

                    bad = still_active & (En > E + self._ls_rel_tol * E.abs()) & (alpha > self._ls_min_alpha)

                dot_n = gnx * mnx + gny * mny + gnz * mnz
                gtnx = gnx - dot_n * mnx
                gtny = gny - dot_n * mny
                gtnz = gnz - dot_n * mnz

                sx, sy_, sz = mnx - mx, mny - my, mnz - mz
                yx, yy, yz = gtnx - gtx, gtny - gty, gtnz - gtz
                ss = (sx * sx + sy_ * sy_ + sz * sz).sum(dim=1)  # (P, B_cur)
                sy = (sx * yx + sy_ * yy + sz * yz).sum(dim=1)    # (P, B_cur)
                alpha_new = torch.where(
                    sy > 0.0,
                    (ss / sy.clamp_min(1e-30)).clamp(1e-6, max_alpha),
                    (alpha * 2.0).clamp_max(max_alpha),
                )
                alpha = torch.where(still_active, alpha_new, alpha)
                mx, my, mz = mnx, mny, mnz
                E = torch.where(still_active, En, E)
                gtx = torch.where(act_3d, gtnx, gtx)
                gty = torch.where(act_3d, gtny, gty)
                gtz = torch.where(act_3d, gtnz, gtz)

            if active_cols.numel() > 0:
                if active_cols.numel() == B_tot:
                    return mx, my, mz, total_iters_sum
                out_x[:, :, active_cols] = mx
                out_y[:, :, active_cols] = my
                out_z[:, :, active_cols] = mz
            return out_x, out_y, out_z, total_iters_sum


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
