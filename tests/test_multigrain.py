"""Verification tests: multi-grain disjoint connected-component Fredkin-Koehler solver.
1. Exact per-grain solid-angle identity B @ 1_c == -1_c on disjoint spheres.
2. Exact dipole-dipole interaction energy (head-to-tail & side-by-side) vs analytical formula.
3. Two randomly oriented interacting grains (Fe + Magnetite) exact adjoint, gradient FD, and Riemannian HVP!
"""
from __future__ import annotations

import math
import numpy as np
from ferrofem import (
    make_sphere_mesh,
    make_cube_mesh,
    merge_meshes,
    FerroFEM,
    normalize,
    tangent_basis,
    iron,
    magnetite,
    MU0,
)


def test_two_sphere_dipole_interaction():
    """Two uniformly magnetized 20 nm spheres separated by R = 80 nm must match exact point-dipole interaction."""
    D = 20e-9
    R = 80e-9
    s1 = make_sphere_mesh(D, n_sub=2, n_rad=1)
    s2 = make_sphere_mesh(D, n_sub=2, n_rad=1)

    mat = {"Ms": 4.8e5, "A": 1.33e-11, "K1": 0.0, "T_K": 300.0}
    mu_sphere = mat["Ms"] * s1.total_volume
    E_dip_unit = (MU0 / (4.0 * math.pi)) * (mu_sphere ** 2) / (R ** 3)

    # Case A: Head-to-tail along z -> E_anti - E_para = +4 * E_dip_unit
    mesh_z = merge_meshes([s1, s2], shifts=[(0.0, 0.0, 0.0), (0.0, 0.0, R)])
    model_z = FerroFEM(mesh_z, mat, use_demag=True)
    assert model_z.demag.n_components == 2

    # Check per-component solid-angle identity B @ 1_c == -1_c
    b_comp = model_z.demag.comp_labels[mesh_z.bnode_ids]
    for cid in (0, 1):
        ind = (b_comp == cid).astype(np.float64)
        err_c = float(np.max(np.abs(model_z.demag.B @ ind + ind)))
        assert err_c < 1e-13, f"Component {cid} B@1_c + 1_c error: {err_c}"

    n1 = s1.n_nodes
    m_para = np.tile([0.0, 0.0, 1.0], (mesh_z.n_nodes, 1))
    m_anti = m_para.copy()
    m_anti[n1:, :] = [0.0, 0.0, -1.0]
    dE_ht = model_z.energy_components(m_anti)["demag"] - model_z.energy_components(m_para)["demag"]
    dE_ht_ana = 4.0 * E_dip_unit
    rel_ht = abs(dE_ht - dE_ht_ana) / abs(dE_ht_ana)

    # Case B: Side-by-side along x -> E_para - E_anti = +2 * E_dip_unit
    mesh_x = merge_meshes([s1, s2], shifts=[(0.0, 0.0, 0.0), (R, 0.0, 0.0)])
    model_x = FerroFEM(mesh_x, mat, use_demag=True)
    dE_ss = model_x.energy_components(m_para)["demag"] - model_x.energy_components(m_anti)["demag"]
    dE_ss_ana = 2.0 * E_dip_unit
    rel_ss = abs(dE_ss - dE_ss_ana) / abs(dE_ss_ana)

    print(f"[Dipole Head-to-Tail] dE={dE_ht:.6e} J, exact={dE_ht_ana:.6e} J, rel_err={rel_ht:.3e}")
    print(f"[Dipole Side-by-Side] dE={dE_ss:.6e} J, exact={dE_ss_ana:.6e} J, rel_err={rel_ss:.3e}")
    assert rel_ht < 1e-2
    assert rel_ss < 1e-2


def test_two_grain_random_euler_hvp():
    """Two disjoint interacting grains (Fe + Magnetite, different Bunge Euler angles) exact adjoint & HVP."""
    c1 = make_cube_mesh(40e-9, 3)
    c2 = make_cube_mesh(40e-9, 3)
    mesh = merge_meshes([c1, c2], shifts=[(0.0, 0.0, 0.0), (55e-9, 10e-9, -5e-9)])

    m1 = dict(iron(300.0), euler_deg=(30.0, 50.0, 10.0))
    m2 = dict(magnetite(20.0), euler_deg=(120.0, 75.0, 210.0))
    model = FerroFEM(mesh, m1, use_demag=True, materials_by_subdomain={1: m1, 2: m2})
    assert model.demag.n_components == 2

    rng = np.random.default_rng(777)
    m = normalize(rng.normal(size=(mesh.n_nodes, 3)))
    v = rng.normal(size=(mesh.n_nodes, 3)); v /= np.linalg.norm(v)
    w = rng.normal(size=(mesh.n_nodes, 3)); w /= np.linalg.norm(w)

    lhs = float(np.sum(v * model.demag.apply_forward(w)))
    rhs = float(np.sum(w * model.demag.apply_adjoint(v)))
    adj_err = abs(lhs - rhs) / max(abs(lhs), 1e-30)

    eps_g = 1e-5
    E0, g0 = model.eg(m, in_kT=True)
    Ep, _ = model.eg(m + eps_g * v, in_kT=True)
    Em, _ = model.eg(m - eps_g * v, in_kT=True)
    grad_err = abs((Ep - Em) / (2.0 * eps_g) - float(np.sum(g0 * v))) / abs(float(np.sum(g0 * v)))

    eps_h = 1e-6
    _, gp = model.eg(m + eps_h * v, in_kT=True)
    _, gm = model.eg(m - eps_h * v, in_kT=True)
    hvp_fd = (gp - gm) / (2.0 * eps_h)
    hvp_ana = model.hess_euclid(m, v, in_kT=True)
    hvp_err = float(np.linalg.norm(hvp_ana - hvp_fd) / np.linalg.norm(hvp_ana))

    V_tan = tangent_basis(m)
    x = rng.normal(size=2 * mesh.n_nodes); x /= np.linalg.norm(x)
    y = rng.normal(size=2 * mesh.n_nodes); y /= np.linalg.norm(y)
    Hx = model.riemann_hvp(m, V_tan, x, g_euclid=g0, in_kT=True)
    Hy = model.riemann_hvp(m, V_tan, y, g_euclid=g0, in_kT=True)
    rsym = abs(float(y @ Hx) - float(x @ Hy)) / max(abs(float(y @ Hx)), 1e-30)

    print(f"[Two-Grain Fe+Fe3O4 HVP] adj={adj_err:.2e}, grad_fd={grad_err:.2e}, ehvp_fd={hvp_err:.2e}, rsym={rsym:.2e}")
    assert adj_err < 1e-13
    assert grad_err < 1e-8
    assert hvp_err < 1e-8
    assert rsym < 1e-13


if __name__ == "__main__":
    test_two_sphere_dipole_interaction()
    test_two_grain_random_euler_hvp()
    print("ALL MULTI-GRAIN INTERACTION TESTS PASSED!")
