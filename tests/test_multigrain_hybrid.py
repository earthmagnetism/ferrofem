"""Verification: Hybrid near-exact Lindholm + far-field dipole/quadrupole multipole BEM."""
from __future__ import annotations

import numpy as np

from ferrofem.demag import DemagSolver
from ferrofem.fem import assemble_fem
from ferrofem.materials import magnetite
from ferrofem.mesh import make_cube_mesh, merge_meshes
from ferrofem.model import FerroFEM, tangent_basis


def _build_four_grain_array():
    """2x2 array of 30 nm cubes with mixed near (65 nm) and far (140 nm) pairs."""
    base = make_cube_mesh(30e-9, 3)
    offsets = [
        (0.0, 0.0, 0.0),
        (65e-9, 0.0, 0.0),
        (0.0, 140e-9, 0.0),
        (65e-9, 140e-9, 0.0),
    ]
    return merge_meshes([base] * 4, shifts=offsets), base


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _make_nonuniform_m(mesh) -> np.ndarray:
    c = mesh.coords * 1e9  # nm
    m = np.column_stack([
        np.cos(0.03 * c[:, 0] + 0.02 * c[:, 1]) + 0.3 * np.sin(0.05 * c[:, 2]),
        np.sin(0.025 * c[:, 1] - 0.02 * c[:, 0]) + 0.4,
        0.5 * np.cos(0.04 * c[:, 2] + 0.015 * c[:, 0]) - 0.25,
    ])
    return _normalize(m)


def test_hybrid_multipoles():
    mesh, base = _build_four_grain_array()
    mat = magnetite(300.0)
    rng = np.random.default_rng(702)

    model_dense = FerroFEM(mesh, mat, B_ext=(1e-2, -0.5e-2, 0.8e-2), demag_backend="dense")
    model_hyb = FerroFEM(mesh, mat, B_ext=(1e-2, -0.5e-2, 0.8e-2), demag_backend="hybrid")

    dem_d = model_dense.demag
    dem_h = model_hyb.demag

    assert dem_h.use_hybrid is True
    assert dem_h.backend_mode == "hybrid_multigrain"
    assert dem_d.use_hybrid is False
    assert dem_d.backend_mode == "dense_multigrain"
    assert dem_h.n_components == 4
    n_near = len(dem_h._near_blocks)
    n_far = len(dem_h._far_pairs)
    print(f"4-grain array: n_nodes={mesh.n_nodes}, n_bnodes={mesh.n_bnodes}, "
          f"near_blocks={n_near}, far_pairs={n_far}")
    assert n_near == 8, f"Expected 8 near blocks (4 self + 4 near), got {n_near}"
    assert n_far == 8, f"Expected 8 far pairs, got {n_far}"

    # 1. Auto-dispatch threshold check
    fem = assemble_fem(mesh)
    dem_auto_hyb = DemagSolver(mesh, fem, demag_backend="auto", dense_nb_limit=50)
    dem_auto_den = DemagSolver(mesh, fem, demag_backend="auto", dense_nb_limit=mesh.n_bnodes + 100)
    assert dem_auto_hyb.use_hybrid is True
    assert dem_auto_den.use_hybrid is False
    print("Auto-dispatch threshold check: PASS")

    # 2. Per-component constant-shift invariance: B_hybrid @ 1^(c) == -1^(c)
    max_shift_err = 0.0
    for cid in range(dem_h.n_components):
        ones_c = np.zeros(mesh.n_bnodes, dtype=np.float64)
        ones_c[dem_h._comp_b_locs[cid]] = 1.0
        err_c = float(np.max(np.abs(dem_h.apply_B(ones_c) + ones_c)))
        max_shift_err = max(max_shift_err, err_c)
    ones_all = np.ones(mesh.n_bnodes, dtype=np.float64)
    err_all = float(np.max(np.abs(dem_h.apply_B(ones_all) + ones_all)))
    print(f"Per-grain B@1^(c)+1^(c) max err = {max_shift_err:.3e}, global = {err_all:.3e}")
    assert max_shift_err < 1e-13
    assert err_all < 1e-13

    # 3. Exact transpose of apply_B and exact adjoint of A_d
    xb = rng.standard_normal(mesh.n_bnodes)
    yb = rng.standard_normal(mesh.n_bnodes)
    lhs_B = float(np.dot(xb, dem_h.apply_B(yb, transpose=False)))
    rhs_B = float(np.dot(yb, dem_h.apply_B(xb, transpose=True)))
    err_B_adj = abs(lhs_B - rhs_B) / max(abs(lhs_B), 1e-30)

    v = rng.standard_normal((mesh.n_nodes, 3))
    w = rng.standard_normal((mesh.n_nodes, 3))
    lhs_A = float(np.sum(v * dem_h.apply_forward(w)))
    rhs_A = float(np.sum(w * dem_h.apply_adjoint(v)))
    err_A_adj = abs(lhs_A - rhs_A) / max(abs(lhs_A), 1e-30)
    print(f"Hybrid transpose err: B = {err_B_adj:.3e}, A_d = {err_A_adj:.3e}")
    assert err_B_adj < 1e-13
    assert err_A_adj < 1e-13

    # 4. Accuracy vs the dense operator on non-uniform 3D magnetization
    m = _make_nonuniform_m(mesh)
    E_d, g_d = model_dense.eg(m, in_kT=True)
    E_h, g_h = model_hyb.eg(m, in_kT=True)
    br_d = model_dense.energy_components(m)
    br_h = model_hyb.energy_components(m)

    rel_E_dem = abs(br_h["demag"] - br_d["demag"]) / abs(br_d["demag"])
    rel_g = float(np.linalg.norm(g_h - g_d) / np.linalg.norm(g_d))

    # Isolated grain demag energy sum to measure pure inter-grain interaction accuracy
    mod_g = FerroFEM(base, mat, demag_backend="dense")
    ng = base.n_nodes
    E_self_sum = 0.0
    for cid in range(4):
        m_g = m[cid * ng:(cid + 1) * ng]
        br_g = mod_g.energy_components(m_g)
        E_self_sum += br_g["demag"]

    E_int_dense = br_d["demag"] - E_self_sum
    E_int_hyb = br_h["demag"] - E_self_sum
    rel_E_int = abs(E_int_hyb - E_int_dense) / max(abs(E_int_dense), 1e-30)
    print(f"Dense vs hybrid: E_demag rel_err = {rel_E_dem:.3e}, g rel_err = {rel_g:.3e}, "
          f"E_interaction rel_err = {rel_E_int:.3e}")
    assert rel_E_dem < 5e-4, f"E_demag mismatch too large: {rel_E_dem}"
    assert rel_g < 1e-3, f"Gradient mismatch too large: {rel_g}"
    assert rel_E_int < 1e-2, f"Interaction energy mismatch too large: {rel_E_int}"

    # 5. Full model Euclidean gradient FD, HVP FD, and Riemannian HVP symmetry
    d = rng.standard_normal((mesh.n_nodes, 3))
    d /= np.linalg.norm(d)
    eps_g = 1e-5
    E_p, _ = model_hyb.eg(m + eps_g * d, in_kT=True)
    E_m, _ = model_hyb.eg(m - eps_g * d, in_kT=True)
    dE_fd = (E_p - E_m) / (2.0 * eps_g)
    dE_an = float(np.sum(g_h * d))
    err_grad_fd = abs(dE_fd - dE_an) / max(abs(dE_an), 1e-30)

    eps_h = 1e-6
    _, g_p = model_hyb.eg(m + eps_h * d, in_kT=True)
    _, g_m = model_hyb.eg(m - eps_h * d, in_kT=True)
    hv_fd = (g_p - g_m) / (2.0 * eps_h)
    hv_an = model_hyb.hess_euclid(m, d, in_kT=True)
    err_hvp_fd = float(np.linalg.norm(hv_fd - hv_an) / np.linalg.norm(hv_an))

    # Riemannian HVP symmetry on tangent space T_m S^2
    V_tan = tangent_basis(m)
    x = rng.standard_normal(2 * mesh.n_nodes)
    x /= np.linalg.norm(x)
    y = rng.standard_normal(2 * mesh.n_nodes)
    y /= np.linalg.norm(y)
    Hx = model_hyb.riemann_hvp(m, V_tan, x, g_euclid=g_h, in_kT=True)
    Hy = model_hyb.riemann_hvp(m, V_tan, y, g_euclid=g_h, in_kT=True)
    lhs_r = float(y @ Hx)
    rhs_r = float(x @ Hy)
    err_rsym = abs(lhs_r - rhs_r) / max(abs(lhs_r), 1e-30)
    print(f"Full model hybrid: grad_FD = {err_grad_fd:.3e}, hvp_FD = {err_hvp_fd:.3e}, rsym = {err_rsym:.3e}")
    assert err_grad_fd < 1e-8
    assert err_hvp_fd < 1e-8
    assert err_rsym < 1e-13

    print("ALL HYBRID MULTIPOLE BEM TESTS PASSED!")


if __name__ == "__main__":
    test_hybrid_multipoles()
