"""Batched block-diagonal relaxation of magnetostatically uncoupled grains."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import sparse

from .gpu import _scipy_csr_to_torch_csr, make_model, recommended_gpu_precision
from .materials import magnetite
from .model import normalize


class BlockDiagonalNonIntGPUSolver:
    """Batched solver for P identical-size grains without inter-grain magnetostatic coupling.

    The non-interacting control for multi-grain FORC: same meshes, materials, crystal rotations,
    field protocol and stopping rule as the coupled run, with the inter-grain demagnetising blocks
    removed. ``material`` defaults to ``magnetite(20.0)``; pass the material dict used by the coupled
    run so that the two runs are matched.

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
        material: dict | None = None,
    ):
        device = torch.device(device)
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

        # Cubic-anisotropy material shared by all plates; each plate gets its own crystal rotation.
        base_mat = dict(material) if material is not None else magnetite(20.0)
        unsupported = [name for name in ("Ku", "Ku2", "Ku1_uni", "Ku2_uni", "K3_hex", "D_bulk", "D_int")
                       if base_mat.get(name, 0.) != 0.]
        if unsupported:
            raise ValueError(f"The block-diagonal solver supports cubic anisotropy only. Unsupported: {unsupported}")
        self.material = dict(base_mat)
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

            # Apply independent demagnetising blocks in one torch.bmm call.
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
            # Freeze each (plate, column) pair when it converges.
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
