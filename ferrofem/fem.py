"""P1 tetrahedral finite-element operator assembly (stiffness, divergence, lumped mass)."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from .mesh import TetMesh


@dataclass
class FEMOperators:
    """Sparse P1 FEM operators on a tetrahedral mesh."""

    K: sparse.csr_matrix      # (N, N) scalar Laplacian stiffness: K_ij = sum_T |T| grad(phi_i) . grad(phi_j)
    Dx: sparse.csr_matrix     # (N, N) divergence coupling: (Dx)_ij = sum_T (|T|/4) d_x(phi_i)
    Dy: sparse.csr_matrix     # (N, N)
    Dz: sparse.csr_matrix     # (N, N)
    V: np.ndarray             # (N,) lumped nodal volumes
    grad_phi: np.ndarray      # (Ne, 4, 3) elementwise shape function gradients


def assemble_fem(mesh: TetMesh) -> FEMOperators:
    """Assemble P1 stiffness K and divergence operators Dx, Dy, Dz."""
    coords = mesh.coords
    tets = mesh.tets
    vols = mesh.vols
    n_nodes = mesh.n_nodes
    n_tets = mesh.n_tets

    # For each tet (p0, p1, p2, p3) with signed vol > 0:
    # grad(phi_a) = -(outward face normal_a * area_a) / (3 * vol) = inward_face_vec_a / (6 * vol)
    # Using outward local faces [[1,2,3], [0,3,2], [0,1,3], [0,2,1]]:
    # cross(v1-v0, v2-v0) points OUTWARD with magnitude 2*area_a, so grad(phi_a) = -cross / (6*vol).
    local_faces = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], dtype=np.int64)
    grad_phi = np.empty((n_tets, 4, 3), dtype=np.float64)
    inv_6v = 1.0 / (6.0 * vols)
    for a in range(4):
        f = local_faces[a]
        p_i = coords[tets[:, f[0]]]
        p_j = coords[tets[:, f[1]]]
        p_k = coords[tets[:, f[2]]]
        grad_phi[:, a, :] = -np.cross(p_j - p_i, p_k - p_i) * inv_6v[:, None]

    # Assemble K_ij = sum_T |T| (grad_phi_a . grad_phi_b)
    # and (D_c)_ij = sum_T (|T|/4) grad_phi_{a,c} (independent of b in T)
    rows = np.repeat(tets, 4, axis=1).ravel()
    cols = np.tile(tets, (1, 4)).ravel()

    K_loc = np.einsum("t,tac,tbc->tab", vols, grad_phi, grad_phi).ravel()
    K = sparse.coo_matrix((K_loc, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    # Enforce exact bit-level symmetry
    K = 0.5 * (K + K.T)

    w_div = 0.25 * vols
    D_mats = []
    for c in range(3):
        # For each tet and local node a, value is (|T|/4) * grad_phi[t, a, c], repeated for all 4 cols b
        d_loc = np.repeat(w_div[:, None] * grad_phi[:, :, c], 4, axis=1).ravel()
        D_mats.append(sparse.coo_matrix((d_loc, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr())

    return FEMOperators(
        K=K,
        Dx=D_mats[0],
        Dy=D_mats[1],
        Dz=D_mats[2],
        V=mesh.node_vols.copy(),
        grad_phi=grad_phi,
    )


def assemble_weighted_operators(
    mesh: TetMesh,
    fem: FEMOperators,
    A_tet: np.ndarray,
    Ms_tet: np.ndarray,
) -> tuple[sparse.csr_matrix, tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]]:
    """Assemble element-weighted exchange stiffness K_ex(A_T) and demag divergence D(Ms_T) for multi-phase grains."""
    tets = mesh.tets
    vols = mesh.vols
    n_nodes = mesh.n_nodes
    grad_phi = fem.grad_phi

    rows = np.repeat(tets, 4, axis=1).ravel()
    cols = np.tile(tets, (1, 4)).ravel()

    K_ex_loc = np.einsum("t,tac,tbc->tab", A_tet * vols, grad_phi, grad_phi).ravel()
    K_ex = sparse.coo_matrix((K_ex_loc, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    K_ex = 0.5 * (K_ex + K_ex.T)

    w_ms = 0.25 * Ms_tet * vols
    D_ms = []
    for c in range(3):
        d_loc = np.repeat(w_ms[:, None] * grad_phi[:, :, c], 4, axis=1).ravel()
        D_ms.append(sparse.coo_matrix((d_loc, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr())
    return K_ex, (D_ms[0], D_ms[1], D_ms[2])
