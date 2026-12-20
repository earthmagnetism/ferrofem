"""Verification tests: mesh geometry, volume conservation, outward normals, and FEM operators."""
from __future__ import annotations

import numpy as np
from unittest import skipUnless
from ferrofem import make_cube_mesh, read_pat, assemble_fem

from reference_files import TO100_PAT, V120_PAT


def _check_mesh_and_fem(name: str, mesh, expected_vol: float | None = None):
    print(f"\n[FEM] {name}: N={mesh.n_nodes}, Ne={mesh.n_tets}, Nb={mesh.n_bnodes}, Nf={mesh.n_faces}")
    # 1. Volume conservation
    vol_sum = mesh.total_volume
    node_vol_sum = float(mesh.node_vols.sum())
    rel_vol_err = abs(vol_sum - node_vol_sum) / vol_sum
    print(f"  total_volume={vol_sum:.6e} m^3, |sum(V_i)-V|/V={rel_vol_err:.2e}")
    assert rel_vol_err < 1e-14, f"Node volume sum mismatch: {rel_vol_err}"
    if expected_vol is not None:
        rel_exp = abs(vol_sum - expected_vol) / expected_vol
        print(f"  expected_vol={expected_vol:.6e} m^3, rel_err={rel_exp:.2e}")
        assert rel_exp < 1e-14

    # 2. Outward surface orientation via divergence theorem: (1/3) sum_f (centroid_f . n_f) * A_f == V
    c_f = mesh.coords[mesh.faces].mean(axis=1)
    div_vol = float(np.sum(np.einsum("ij,ij->i", c_f, mesh.face_normals) * mesh.face_areas) / 3.0)
    rel_div = abs(div_vol - vol_sum) / vol_sum
    print(f"  divergence-theorem volume rel_err={rel_div:.2e}")
    assert rel_div < 1e-13, f"Outward normal orientation error: {rel_div}"

    # 3. FEM operator checks
    fem = assemble_fem(mesh)
    K = fem.K
    sym_err = abs(K - K.T).max()
    ones = np.ones(mesh.n_nodes)
    null_err = np.linalg.norm(K @ ones, ord=np.inf) / abs(K.diagonal()).max()
    # Random non-constant field must have strictly positive Dirichlet energy
    rng = np.random.default_rng(42)
    u = rng.normal(size=mesh.n_nodes)
    dirichlet_E = float(u @ (K @ u))
    print(f"  K sym_err={sym_err:.2e}, K*1 null_err={null_err:.2e}, u^T K u={dirichlet_E:.4e}")
    assert sym_err < 1e-15
    assert null_err < 1e-13
    assert dirichlet_E > 0.0

    # 4. Divergence operator check: for constant m = (1,0,0), sum_i (Dx @ 1)_i == 0 (closed surface flux = 0)
    flux_x = float((fem.Dx @ ones).sum())
    flux_y = float((fem.Dy @ ones).sum())
    flux_z = float((fem.Dz @ ones).sum())
    scale_area = float(mesh.face_areas.sum())
    print(f"  closed-surface net flux / area: ({flux_x/scale_area:.2e}, {flux_y/scale_area:.2e}, {flux_z/scale_area:.2e})")
    assert max(abs(flux_x), abs(flux_y), abs(flux_z)) / scale_area < 1e-13


def test_cube_fem():
    L = 60e-9
    mesh = make_cube_mesh(L, 6)
    _check_mesh_and_fem("cube60_n6", mesh, expected_vol=L**3)


@skipUnless(TO100_PAT.is_file() or V120_PAT.is_file(), "Optional PATRAN meshes required")
def test_pat_meshes_fem():
    if TO100_PAT.exists():
        _check_mesh_and_fem("to_100nm.pat", read_pat(TO100_PAT))
    if V120_PAT.exists():
        _check_mesh_and_fem("V120_mesh.pat", read_pat(V120_PAT))


if __name__ == "__main__":
    test_cube_fem()
    if TO100_PAT.is_file() or V120_PAT.is_file():
        test_pat_meshes_fem()
    print("\nALL FEM TESTS PASSED!")
