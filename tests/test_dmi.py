"""Verification tests: bulk & interfacial DMI analytical spiral energies, gradient FD, and exact Riemannian HVP."""
from __future__ import annotations

import math
import numpy as np
from ferrofem import make_cube_mesh, FerroFEM, normalize, tangent_basis


def test_dmi_analytical_spirals():
    """Verify bulk DMI on a Bloch helix (-D_bulk * k * V) and interfacial DMI on a Neel cycloid (+D_int * k * V)."""
    L = 40e-9
    mesh = make_cube_mesh(L, 8)
    V_tot = L ** 3
    k = 0.5 * math.pi / L  # gentle 90-deg twist across L -> small P1 discretization error

    # 1. Bulk DMI on Bloch helix m(z) = (cos kz, sin kz, 0): m . (curl m) = -k
    D_bulk = 3.0e-3  # 3 mJ/m^2
    mat_b = {"Ms": 4.8e5, "A": 1.33e-11, "K1": 0.0, "D_bulk": D_bulk, "T_K": 300.0}
    model_b = FerroFEM(mesh, mat_b, use_demag=False)
    z = mesh.coords[:, 2]
    m_helix = np.column_stack([np.cos(k * z), np.sin(k * z), np.zeros_like(z)])
    E_b = model_b.energy_components(m_helix)["dmi"]
    E_b_ana = -D_bulk * k * V_tot
    rel_b = abs(E_b - E_b_ana) / abs(E_b_ana)
    print(f"[Bulk DMI Helix] E={E_b:.6e} J, ana={E_b_ana:.6e} J, rel_err={rel_b:.3e}")
    assert rel_b < 1e-2

    # 2. Interfacial DMI on Neel cycloid m(x) = (sin kx, 0, cos kx): mz d_x mx - mx d_x mz = +k
    D_int = 2.5e-3
    mat_i = {"Ms": 4.8e5, "A": 1.33e-11, "K1": 0.0, "D_int": D_int, "T_K": 300.0}
    model_i = FerroFEM(mesh, mat_i, use_demag=False)
    x = mesh.coords[:, 0]
    m_cyc = np.column_stack([np.sin(k * x), np.zeros_like(x), np.cos(k * x)])
    E_i = model_i.energy_components(m_cyc)["dmi"]
    E_i_ana = +D_int * k * V_tot
    rel_i = abs(E_i - E_i_ana) / abs(E_i_ana)
    print(f"[Interfacial DMI Cycloid] E={E_i:.6e} J, ana={E_i_ana:.6e} J, rel_err={rel_i:.3e}")
    assert rel_i < 1e-2


def test_dmi_hvp_and_symmetry():
    """Verify combined bulk + interfacial DMI + demag gradient FD, Euclidean HVP FD, and Riemannian symmetry."""
    mesh = make_cube_mesh(40e-9, 4)
    mat = {"Ms": 4.8e5, "A": 1.33e-11, "K1": -1.3e4, "D_bulk": 2.0e-3, "D_int": 1.5e-3, "T_K": 300.0}
    model = FerroFEM(mesh, mat, use_demag=True)

    rng = np.random.default_rng(77)
    m = normalize(rng.normal(size=(mesh.n_nodes, 3)))
    v = rng.normal(size=(mesh.n_nodes, 3)); v /= np.linalg.norm(v)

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

    print(f"[Bulk+Int DMI HVP] grad_fd={grad_err:.2e}, ehvp_fd={hvp_err:.2e}, rsym={rsym:.2e}")
    assert grad_err < 1e-8
    assert hvp_err < 1e-8
    assert rsym < 1e-14


if __name__ == "__main__":
    test_dmi_analytical_spirals()
    test_dmi_hvp_and_symmetry()
    print("ALL BULK & INTERFACIAL DMI TESTS PASSED!")
