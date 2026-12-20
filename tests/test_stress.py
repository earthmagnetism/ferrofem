"""Verification tests: magnetoelastic / stress energy, gradient, exact HVP, and uniaxial analytical match."""
from __future__ import annotations

import math
import numpy as np
from ferrofem import (
    make_cube_mesh,
    FerroFEM,
    normalize,
    tangent_basis,
    iron,
    stress_tensor_from_voigt,
    uniaxial_stress_tensor,
)


def test_uniaxial_stress_analytical():
    """Verify E_me = -(3/2) * lam_s * sigma * V * cos^2(theta) to machine precision."""
    L = 60e-9
    mesh = make_cube_mesh(L, 4)
    lam_s = 20.0e-6   # typical Fe/magnetite magnetostriction
    sigma = 500.0e6   # 500 MPa tensile stress
    axis = np.array([1.0, 2.0, -1.0])
    axis /= np.linalg.norm(axis)

    S = uniaxial_stress_tensor(mesh.n_nodes, sigma, axis, lam_s)
    model = FerroFEM(mesh, iron(590.0), use_demag=True, stress_tensor=S)

    m_dir = np.array([0.4, -0.3, math.sqrt(1.0 - 0.16 - 0.09)])
    m = np.tile(m_dir, (mesh.n_nodes, 1))
    cos_th = float(m_dir @ axis)
    E_ana = -1.5 * lam_s * sigma * (L ** 3) * (cos_th ** 2)
    E_num = model.energy_components(m)["stress"]
    rel_err = abs(E_num - E_ana) / abs(E_ana)
    print(f"[Uniaxial Stress] E_me={E_num:.12e} J, ana={E_ana:.12e} J, rel_err={rel_err:.2e}")
    assert rel_err < 1e-14


def test_spatially_varying_voigt_stress_hvp():
    """Verify spatially varying full 6-component Voigt stress gradient & Riemannian HVP vs central FD."""
    mesh = make_cube_mesh(60e-9, 4)
    rng = np.random.default_rng(2026)
    sigma_voigt = rng.normal(scale=300e6, size=(mesh.n_nodes, 6))
    S = stress_tensor_from_voigt(sigma_voigt, lam100=21e-6, lam111=-21e-6)
    model = FerroFEM(mesh, iron(590.0), use_demag=True, stress_tensor=S)

    m = normalize(rng.normal(size=(mesh.n_nodes, 3)))
    v = rng.normal(size=(mesh.n_nodes, 3))
    v /= np.linalg.norm(v)

    eps = 1e-5
    E0, g0 = model.eg(m, in_kT=True)
    Ep, _ = model.eg(m + eps * v, in_kT=True)
    Em, _ = model.eg(m - eps * v, in_kT=True)
    grad_err = abs((Ep - Em) / (2.0 * eps) - float(np.sum(g0 * v))) / abs(float(np.sum(g0 * v)))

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

    print(f"[Voigt Stress HVP] grad_fd={grad_err:.2e}, ehvp_fd={hvp_err:.2e}, rsym={rsym:.2e}")
    assert grad_err < 1e-8
    assert hvp_err < 1e-8
    assert rsym < 1e-14


if __name__ == "__main__":
    test_uniaxial_stress_analytical()
    test_spatially_varying_voigt_stress_hvp()
    print("ALL STRESS / MAGNETOSTRICTION TESTS PASSED!")
