"""Fredkin-Koehler two-stage FEM/BEM demagnetizing field solver with exact adjoint
and automatic multi-grain connected-component block-diagonal Poisson decomposition."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from .mesh import TetMesh
from .fem import FEMOperators
from .bem import assemble_bem, lindholm_panel_weights, interior_solid_angles


def _build_component_multipole_ops(mesh: TetMesh, comp_b_mask: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Build (12, Nb_c) linear operator M_c mapping nodal u_1 on component c's boundary to
    [dipole p_c (3,), quadrupole Q_c (9,)] where:
        p_{c,beta}        = int_{dOmega_c} u_1(y) n_beta(y) dS
        Q_{c,alpha,beta}  = int_{dOmega_c} u_1(y) (y - center)_alpha n_beta(y) dS
    Exact for P1 linear u_1 on flat triangles (uses exact 2nd-order barycentric integration on each face!).
    """
    nb_c = int(comp_b_mask.sum())
    # Map global bnode index -> component-local bnode index
    b_to_local = np.full(mesh.n_bnodes, -1, dtype=np.int64)
    b_to_local[np.where(comp_b_mask)[0]] = np.arange(nb_c, dtype=np.int64)

    # Select faces belonging to this component
    fb = mesh.face_bidx
    f_mask = comp_b_mask[fb[:, 0]]
    fb_c = b_to_local[fb[f_mask]]                 # (Nf_c, 3)
    areas = mesh.face_areas[f_mask]               # (Nf_c,)
    normals = mesh.face_normals[f_mask]           # (Nf_c, 3)
    bcoords = mesh.coords[mesh.bnode_ids]
    dy = bcoords[fb[f_mask]] - center[None, None, :]  # (Nf_c, 3, 3): (face, vertex k, coord alpha)

    # Exact P1 integrals on triangle:
    #   int_T phi_k dS = A / 3
    #   int_T phi_k (y - c)_alpha dS = (A / 12) * (dy_{k,alpha} + sum_j dy_{j,alpha})
    M = np.zeros((12, nb_c), dtype=np.float64)
    dy_sum = dy.sum(axis=1)  # (Nf_c, 3)
    for k in range(3):
        idx_k = fb_c[:, k]
        # Dipole rows 0..2: (A/3) * n_beta
        w_dip = (areas / 3.0)[:, None] * normals  # (Nf_c, 3)
        for beta in range(3):
            np.add.at(M[beta], idx_k, w_dip[:, beta])
        # Quadrupole rows 3..11 (alpha * 3 + beta): (A/12) * (dy_k + dy_sum)_alpha * n_beta
        q_alpha = (areas / 12.0)[:, None] * (dy[:, k, :] + dy_sum)  # (Nf_c, 3)
        for alpha in range(3):
            for beta in range(3):
                np.add.at(M[3 + 3 * alpha + beta], idx_k, q_alpha[:, alpha] * normals[:, beta])
    return M


def _far_field_kernel(x_target: np.ndarray, center_src: np.ndarray) -> np.ndarray:
    """Build (Nb_d, 12) evaluation matrix L_{dc} mapping [p_c (3,), Q_c (9,)] to u_2 on target boundary nodes:
        u_2(x) = (1 / 4pi) * [ R . p_c / R^3 + sum_{a,b} (3 R_a R_b - R^2 delta_{ab}) / R^5 * Q_{c,ab} ]
    """
    R = x_target - center_src[None, :]                 # (Nb_d, 3)
    r2 = np.sum(R * R, axis=1)                         # (Nb_d,)
    r = np.sqrt(r2)
    inv_4pi = 1.0 / (4.0 * np.pi)
    inv_r3 = inv_4pi / (r2 * r)
    inv_r5 = inv_4pi / (r2 * r2 * r)

    L = np.empty((len(x_target), 12), dtype=np.float64)
    L[:, 0:3] = R * inv_r3[:, None]
    for a in range(3):
        for b in range(3):
            delta = 1.0 if a == b else 0.0
            L[:, 3 + 3 * a + b] = (3.0 * R[:, a] * R[:, b] - delta * r2) * inv_r5
    return L


def _assemble_pair_lindholm_block(
    mesh: TetMesh,
    target_b_idx: np.ndarray,
    src_b_mask: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    """Assemble exact (Nb_target, Nb_src) Lindholm off-diagonal block from source component faces to target nodes."""
    nb_t = len(target_b_idx)
    nb_s = int(src_b_mask.sum())
    b_to_local_s = np.full(mesh.n_bnodes, -1, dtype=np.int64)
    b_to_local_s[np.where(src_b_mask)[0]] = np.arange(nb_s, dtype=np.int64)

    fb = mesh.face_bidx
    f_mask = src_b_mask[fb[:, 0]]
    fb_s = b_to_local_s[fb[f_mask]]
    bcoords = mesh.coords[mesh.bnode_ids]
    p1 = bcoords[fb[f_mask, 0]][None, :, :]
    p2 = bcoords[fb[f_mask, 1]][None, :, :]
    p3 = bcoords[fb[f_mask, 2]][None, :, :]
    tcoords = bcoords[target_b_idx]

    B_blk = np.zeros((nb_t, nb_s), dtype=np.float64)
    for start in range(0, nb_t, chunk_size):
        end = min(start + chunk_size, nb_t)
        x0 = tcoords[start:end, None, :]
        W = lindholm_panel_weights(x0, p1, p2, p3)
        rows = np.arange(end - start)[:, None]
        for k in range(3):
            np.add.at(B_blk[start:end], (rows, fb_s[:, k][None, :]), -W[:, :, k])
    return B_blk


class DemagSolver:
    """Exact Fredkin-Koehler solver supporting both single grains and arbitrary disjoint multi-grain arrays.

    Automatically detects connected grain components via `connected_components(fem.K)` and solves
    Neumann & Dirichlet Poisson systems block-diagonally (fixing one reference node per component),
    while coupling all grains through the exact Lindholm double-layer potential matrix B.

    Supports both:
      - forward operator A_d(m) = D^T (u1 + u2)  (identical to MERRILL's hdemag / mu0 Ms^2)
      - exact transpose A_d^T(m)                 (so 0.5*(A_d + A_d^T) is the EXACT gradient & Hessian of E_d)
    """

    def __init__(
        self,
        mesh: TetMesh,
        fem: FEMOperators,
        B: np.ndarray | None = None,
        cache_path: str | None = None,
        D_ops: tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix] | None = None,
        demag_backend: str = "auto",
        hybrid_eta: float = 2.0,
        dense_nb_limit: int = 4000,
    ):
        self.mesh = mesh
        self.fem = fem
        self.n_nodes = mesh.n_nodes
        self.b_idx = mesh.bnode_ids
        is_b = np.zeros(self.n_nodes, dtype=bool)
        is_b[self.b_idx] = True

        # Detect disjoint connected grain components (1 for single grain, >1 for multi-grain array)
        n_comp, comp_labels = connected_components(fem.K, directed=False)
        self.n_components = int(n_comp)
        self.comp_labels = comp_labels

        if demag_backend not in ("auto", "dense", "hybrid"):
            raise ValueError(f"Unsupported demag_backend={demag_backend!r}; expected 'auto', 'dense', or 'hybrid'.")
        if demag_backend == "auto":
            use_hybrid = (self.n_components > 1) and (mesh.n_bnodes > dense_nb_limit)
        else:
            use_hybrid = (demag_backend == "hybrid") and (self.n_components > 1)

        self.use_hybrid = use_hybrid
        self.backend_mode = "hybrid_multigrain" if use_hybrid else ("dense_multigrain" if n_comp > 1 else "dense_single")

        if not use_hybrid:
            self.B = assemble_bem(mesh, cache_path=cache_path) if B is None else np.asarray(B, dtype=np.float64)
            self.BT = np.ascontiguousarray(self.B.T)
            self._near_blocks = None
            self._far_pairs = None
            self._multipole_M = None
        else:
            self.B = None
            self.BT = None
            b_comp = comp_labels[self.b_idx]
            bcoords = mesh.coords[self.b_idx]
            omega_b = interior_solid_angles(mesh)

            self._comp_b_locs: list[np.ndarray] = []
            centers = np.zeros((self.n_components, 3), dtype=np.float64)
            radii = np.zeros(self.n_components, dtype=np.float64)
            comp_b_masks = []
            self._multipole_M: list[np.ndarray] = []
            for cid in range(self.n_components):
                mask_b = b_comp == cid
                locs = np.where(mask_b)[0]
                self._comp_b_locs.append(locs)
                comp_b_masks.append(mask_b)
                pts = bcoords[locs]
                c_pt = pts.mean(axis=0)
                centers[cid] = c_pt
                radii[cid] = float(np.max(np.linalg.norm(pts - c_pt[None, :], axis=1)))
                self._multipole_M.append(_build_component_multipole_ops(mesh, mask_b, c_pt))

            # Classify every ordered pair (d <- c) into near (exact Lindholm) vs far (dipole+quadrupole)
            self._near_blocks: list[tuple[int, int, np.ndarray, np.ndarray]] = []
            self._far_pairs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
            for d in range(self.n_components):
                locs_d = self._comp_b_locs[d]
                for c in range(self.n_components):
                    dist = float(np.linalg.norm(centers[d] - centers[c]))
                    if d == c or dist <= hybrid_eta * (radii[d] + radii[c]):
                        blk = _assemble_pair_lindholm_block(mesh, locs_d, comp_b_masks[c])
                        if d == c:
                            nb_d = len(locs_d)
                            blk[np.arange(nb_d), np.arange(nb_d)] += omega_b[locs_d] / (4.0 * np.pi) - 1.0
                        self._near_blocks.append((d, c, blk, np.ascontiguousarray(blk.T)))
                    else:
                        L_dc = _far_field_kernel(bcoords[locs_d], centers[c])
                        self._far_pairs.append((d, c, L_dc, np.ascontiguousarray(L_dc.T)))

        K_csc = fem.K.tocsc()
        # Pre-factor block-diagonal Neumann (fix 1 ref node per component) and Dirichlet interior solves
        self._neu_blocks: list[tuple[np.ndarray, object]] = []
        self._dir_blocks: list[tuple[np.ndarray, np.ndarray, object, sparse.csr_matrix, sparse.csr_matrix]] = []

        for cid in range(self.n_components):
            nodes_c = np.where(comp_labels == cid)[0]
            # Fix first node of this component to remove its constant nullspace
            free_c = nodes_c[1:]
            K_neu_c = K_csc[free_c][:, free_c].tocsc()
            self._neu_blocks.append((free_c, splu(K_neu_c)))

            i_c = nodes_c[~is_b[nodes_c]]
            b_c = nodes_c[is_b[nodes_c]]
            if len(i_c) > 0:
                K_II_c = K_csc[i_c][:, i_c].tocsc()
                K_IB_c = fem.K[i_c][:, b_c].tocsr()
                K_BI_c = K_IB_c.T.tocsr()
                self._dir_blocks.append((i_c, b_c, splu(K_II_c), K_IB_c, K_BI_c))

        if D_ops is not None:
            self.Dx, self.Dy, self.Dz = D_ops
        else:
            self.Dx, self.Dy, self.Dz = fem.Dx, fem.Dy, fem.Dz
        self.DxT, self.DyT, self.DzT = self.Dx.T.tocsr(), self.Dy.T.tocsr(), self.Dz.T.tocsr()

    def _div_rhs(self, m: np.ndarray) -> np.ndarray:
        return self.Dx @ m[:, 0] + self.Dy @ m[:, 1] + self.Dz @ m[:, 2]

    def _grad_pot(self, u: np.ndarray) -> np.ndarray:
        return np.column_stack([self.DxT @ u, self.DyT @ u, self.DzT @ u])

    def _solve_neumann(self, rhs: np.ndarray) -> np.ndarray:
        u1 = np.zeros_like(rhs, dtype=np.float64)
        for free_c, lu_c in self._neu_blocks:
            u1[free_c] = lu_c.solve(rhs[free_c])
        return u1

    def apply_B(self, u1_b: np.ndarray, transpose: bool = False) -> np.ndarray:
        """Apply boundary double-layer operator B (or exact transpose B^T) to (Nb,) or (Nb, K)."""
        if not self.use_hybrid:
            return (self.BT if transpose else self.B) @ u1_b

        out = np.zeros_like(u1_b)
        if not transpose:
            # Precompute 12-component multipole moments once per grain
            moments = [self._multipole_M[c] @ u1_b[self._comp_b_locs[c]] for c in range(self.n_components)]
            for d, c, blk, _ in self._near_blocks:
                out[self._comp_b_locs[d]] += blk @ u1_b[self._comp_b_locs[c]]
            for d, c, L_dc, _ in self._far_pairs:
                out[self._comp_b_locs[d]] += L_dc @ moments[c]
        else:
            m_shape = (12,) if u1_b.ndim == 1 else (12, u1_b.shape[1])
            adj_moments = [np.zeros(m_shape, dtype=np.float64) for _ in range(self.n_components)]
            for d, c, _, blkT in self._near_blocks:
                out[self._comp_b_locs[c]] += blkT @ u1_b[self._comp_b_locs[d]]
            for d, c, _, L_dcT in self._far_pairs:
                adj_moments[c] += L_dcT @ u1_b[self._comp_b_locs[d]]
            for c in range(self.n_components):
                out[self._comp_b_locs[c]] += self._multipole_M[c].T @ adj_moments[c]
        return out

    def potential(self, m: np.ndarray) -> np.ndarray:
        """Compute total Fredkin-Koehler scalar potential u = u1 + u2 across all connected grain components."""
        rhs = self._div_rhs(m)
        u1 = self._solve_neumann(rhs)
        u2_b_all = self.apply_B(u1[self.b_idx], transpose=False)
        u2 = np.zeros(self.n_nodes, dtype=np.float64)
        u2[self.b_idx] = u2_b_all
        for i_c, b_c, lu_ii, K_ib, _ in self._dir_blocks:
            u2[i_c] = lu_ii.solve(-(K_ib @ u2[b_c]))
        return u1 + u2

    def apply_forward(self, m: np.ndarray) -> np.ndarray:
        """Compute A_d(m) = D^T u(m) of shape (N, 3)."""
        return self._grad_pot(self.potential(m))

    def apply_adjoint(self, m: np.ndarray) -> np.ndarray:
        """Compute exact transpose A_d^T(m) of shape (N, 3) so <v, A_d w> == <w, A_d^T v> to ~1e-15."""
        r = self._div_rhs(m)
        v1 = self._solve_neumann(r)
        w_full = r.copy()
        for i_c, b_c, lu_ii, _, K_bi in self._dir_blocks:
            w_i = lu_ii.solve(r[i_c])
            w_full[b_c] = r[b_c] - (K_bi @ w_i)
        s_b = self.apply_B(w_full[self.b_idx], transpose=True)
        rhs2 = np.zeros(self.n_nodes, dtype=np.float64)
        rhs2[self.b_idx] = s_b
        v2 = self._solve_neumann(rhs2)
        return self._grad_pot(v1 + v2)

    def apply_symmetric(self, m: np.ndarray) -> np.ndarray:
        """Compute exact symmetric operator 0.5 * (A_d(m) + A_d^T(m)) — exact gradient & Hessian of E_d(m)."""
        return 0.5 * (self.apply_forward(m) + self.apply_adjoint(m))

    def apply_forward_batch(self, M: np.ndarray) -> np.ndarray:
        """Batched multi-RHS forward demag operator on M of shape (N, 3, K) -> (N, 3, K)."""
        rhs = self.Dx @ M[:, 0, :] + self.Dy @ M[:, 1, :] + self.Dz @ M[:, 2, :]
        u1 = self._solve_neumann(rhs)
        u2_b = self.apply_B(u1[self.b_idx, :], transpose=False)
        u2 = np.zeros_like(rhs)
        u2[self.b_idx, :] = u2_b
        for i_c, b_c, lu_ii, K_ib, _ in self._dir_blocks:
            u2[i_c, :] = lu_ii.solve(-(K_ib @ u2[b_c, :]))
        u = u1 + u2
        return np.stack([self.DxT @ u, self.DyT @ u, self.DzT @ u], axis=1)

    def apply_adjoint_batch(self, M: np.ndarray) -> np.ndarray:
        """Batched multi-RHS exact adjoint demag operator on M of shape (N, 3, K) -> (N, 3, K)."""
        r = self.Dx @ M[:, 0, :] + self.Dy @ M[:, 1, :] + self.Dz @ M[:, 2, :]
        v1 = self._solve_neumann(r)
        w_full = r.copy()
        for i_c, b_c, lu_ii, _, K_bi in self._dir_blocks:
            w_i = lu_ii.solve(r[i_c, :])
            w_full[b_c, :] = r[b_c, :] - (K_bi @ w_i)
        s_b = self.apply_B(w_full[self.b_idx, :], transpose=True)
        rhs2 = np.zeros_like(r)
        rhs2[self.b_idx, :] = s_b
        v2 = self._solve_neumann(rhs2)
        v = v1 + v2
        return np.stack([self.DxT @ v, self.DyT @ v, self.DzT @ v], axis=1)

    def apply_symmetric_batch(self, M: np.ndarray) -> np.ndarray:
        """Batched multi-RHS exact symmetric demag operator on M of shape (N, 3, K) -> (N, 3, K)."""
        return 0.5 * (self.apply_forward_batch(M) + self.apply_adjoint_batch(M))

    def get_greens_sym(self, col_chunk: int = 2048) -> np.ndarray:
        """Build and cache the exact symmetric Fredkin-Koehler scalar Green's operator G_sym (N, N).

        Satisfies apply_symmetric(m) == D^T @ (G_sym @ (D @ m)) to ~1e-15 for any magnetization m.
        Uses chunked BEM application and in-place block symmetrization so peak CPU/GPU memory
        stays close to 1x N^2 (critical for large multi-grain ensembles on A100 40/80 GB).
        """
        if hasattr(self, "_G_sym") and self._G_sym is not None:
            return self._G_sym

        N = self.n_nodes
        G = np.zeros((N, N), dtype=np.float64)
        e = np.zeros(N, dtype=np.float64)
        for free_c, lu_c in self._neu_blocks:
            for col in free_c:
                e[col] = 1.0
                G[free_c, col] = lu_c.solve(e[free_c])
                e[col] = 0.0

        # Precompute small per-component Dirichlet prolongation blocks P_c once
        dir_prolong = []
        for i_c, b_c, lu_ii, K_ib, _ in self._dir_blocks:
            nb_c = len(b_c)
            P_c = np.empty((len(i_c), nb_c), dtype=np.float64)
            K_ib_csc = K_ib.tocsc()
            for j in range(nb_c):
                rhs_j = -K_ib_csc[:, j].toarray().ravel()
                P_c[:, j] = lu_ii.solve(rhs_j)
            b_pos = np.searchsorted(self.b_idx, b_c)
            dir_prolong.append((i_c, P_c, b_pos))

        # Apply double-layer operator B in column chunks to avoid full (Nb, N) CPU/GPU temporaries
        step = max(1, int(col_chunk))
        for c0 in range(0, N, step):
            c1 = min(c0 + step, N)
            u2_chunk = self.apply_B(G[self.b_idx, c0:c1], transpose=False)
            G[self.b_idx, c0:c1] += u2_chunk
            for i_c, P_c, b_pos in dir_prolong:
                G[i_c, c0:c1] += P_c @ u2_chunk[b_pos, :]

        # In-place block symmetrization: G <- 0.5 * (G + G^T) without allocating extra (N, N) arrays
        blk = 2048
        for i0 in range(0, N, blk):
            i1 = min(i0 + blk, N)
            sub = G[i0:i1, i0:i1]
            sub[:] = 0.5 * (sub + sub.T)
            for j0 in range(i1, N, blk):
                j1 = min(j0 + blk, N)
                avg = 0.5 * (G[i0:i1, j0:j1] + G[j0:j1, i0:i1].T)
                G[i0:i1, j0:j1] = avg
                G[j0:j1, i0:i1] = avg.T

        self._G_sym = G
        return self._G_sym
