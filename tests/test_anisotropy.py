"""Verification tests: arbitrary crystal rotation R in SO(3), arbitrary-axis 2nd/4th-order uniaxial
(tetrataenite/Co), and hexagonal basal 6-fold anisotropy (pyrrhotite/hematite) with exact HVP."""
from __future__ import annotations

import math
import numpy as np
from ferrofem import make_cube_mesh, FerroFEM, normalize, tangent_basis


def _random_rotation(seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def test_rotated_uniaxial_and_hexagonal_analytical():
    """Verify exact analytical energies for rotated uniaxial (Ku1, Ku2) and hexagonal (K3 cos(6 phi) sin^6(theta))."""
    L = 40e-9
    V = L ** 3
    mesh = make_cube_mesh(L, 3)
    R = _random_rotation(42)

    Ku1, Ku2_u, K3 = 3.5e5, 1.2e5, -2.0e4
    mat = {
        "Ms": 4.8e5, "A": 1.33e-11, "K1": 0.0, "K2": 0.0,
        "Ku1_uni": Ku1, "Ku2_uni": Ku2_u, "K3_hex": K3,
        "crystal_axes": R, "T_K": 300.0,
    }
    model = FerroFEM(mesh, mat, use_demag=False)

    # Test state at known polar (theta, phi) in crystal frame, rotated into mesh frame
    theta, phi = 0.73, 1.19
    m_cryst = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    m_mesh = m_cryst @ R.T
    m = np.tile(m_mesh, (mesh.n_nodes, 1))

    E_ana = V * (Ku1 * math.sin(theta)**2 + Ku2_u * math.sin(theta)**4 + K3 * (math.sin(theta)**6) * math.cos(6.0 * phi))
    E_num = model.energy_components(m)["anisotropy"]
    rel_err = abs(E_num - E_ana) / abs(E_ana)
    print(f"[Rotated Uniaxial+Hex] E={E_num:.12e} J, ana={E_ana:.12e} J, rel_err={rel_err:.2e}")
    assert rel_err < 1e-14


def test_general_anisotropy_hvp_fd():
    """Verify combined rotated cubic (K1, K2) + 4th-order uniaxial + hexagonal 6-fold gradient & Riemannian HVP."""
    mesh = make_cube_mesh(40e-9, 4)
    R = _random_rotation(7)
    mat = {
        "Ms": 4.8e5, "A": 1.33e-11,
        "K1": -1.3e4, "K2": -3.1e3,
        "Ku1_uni": 2.0e5, "Ku2_uni": 5.0e4, "K3_hex": 1.8e4,
        "crystal_axes": R, "T_K": 300.0,
    }
    model = FerroFEM(mesh, mat, use_demag=True)

    rng = np.random.default_rng(55)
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

    print(f"[General Anisotropy HVP] grad_fd={grad_err:.2e}, ehvp_fd={hvp_err:.2e}, rsym={rsym:.2e}")
    assert grad_err < 1e-8
    assert hvp_err < 1e-8
    assert rsym < 1e-13


def test_bicrystal_per_subdomain_orientations():
    """Polycrystalline / twinned bicrystal: each subdomain has its own Bunge Euler angles euler_deg + exact HVP."""
    mesh = make_cube_mesh(60e-9, 4)
    centroids = mesh.coords[mesh.tets].mean(axis=1)
    mesh.subdomains = np.where(centroids[:, 0] < 30e-9, 1, 2).astype(np.int64)

    mat1 = {"Ms": 1.27e6, "A": 8.4e-12, "K1": 3.0e4, "Ku1_uni": 1.0e5, "euler_deg": (25.0, 40.0, 15.0), "T_K": 300.0}
    mat2 = {"Ms": 4.8e5, "A": 1.33e-11, "K1": -1.3e4, "K3_hex": 2.0e4, "euler_deg": (110.0, 65.0, 200.0), "T_K": 300.0}
    model = FerroFEM(mesh, mat1, use_demag=True, materials_by_subdomain={1: mat1, 2: mat2})

    rng = np.random.default_rng(1234)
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

    print(f"[Bicrystal Subdomain Euler HVP] grad_fd={grad_err:.2e}, ehvp_fd={hvp_err:.2e}, rsym={rsym:.2e}")
    assert grad_err < 1e-8
    assert hvp_err < 1e-8
    assert rsym < 1e-13


if __name__ == "__main__":
    test_rotated_uniaxial_and_hexagonal_analytical()
    test_general_anisotropy_hvp_fd()
    test_bicrystal_per_subdomain_orientations()
    print("ALL GENERAL ANISOTROPY TESTS PASSED!")
