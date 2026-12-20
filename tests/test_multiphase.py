"""Verification tests: multi-phase / core-shell subdomain materials (Fe core + Fe3O4 shell)."""
from __future__ import annotations

import numpy as np
from ferrofem import make_cube_mesh, FerroFEM, normalize, tangent_basis, iron, magnetite


def _make_core_shell_cube(L: float, n: int, core_frac: float = 0.6):
    mesh = make_cube_mesh(L, n)
    centroids = mesh.coords[mesh.tets].mean(axis=1)
    c0 = 0.5 * L
    half_core = 0.5 * core_frac * L
    in_core = np.all(np.abs(centroids - c0) <= half_core, axis=1)
    mesh.subdomains = np.where(in_core, 1, 2).astype(np.int64)
    return mesh


def test_single_phase_equivalence():
    """Multi-phase with identical materials on core (1) and shell (2) matches single-phase FerroFEM to < 1e-14."""
    mesh = _make_core_shell_cube(60e-9, 4)
    mat = iron(590.0)
    m1 = FerroFEM(mesh, mat, use_demag=True)
    m2 = FerroFEM(mesh, mat, use_demag=True, materials_by_subdomain={1: mat, 2: mat})

    rng = np.random.default_rng(11)
    m = normalize(rng.normal(size=(mesh.n_nodes, 3)))
    E1, g1 = m1.eg(m, in_kT=True)
    E2, g2 = m2.eg(m, in_kT=True)
    e_err = abs(E1 - E2) / abs(E1)
    g_err = float(np.linalg.norm(g1 - g2) / np.linalg.norm(g1))
    print(f"[Single-Phase Limit] rel_E={e_err:.2e}, rel_g={g_err:.2e}")
    assert e_err < 1e-14
    assert g_err < 1e-14


def test_fe_core_magnetite_shell_hvp():
    """Two-phase Fe core + Fe3O4 shell: verify exact adjoint, gradient FD, HVP FD, and Riemannian symmetry."""
    mesh = _make_core_shell_cube(60e-9, 4, core_frac=0.5)
    mat_core = iron(20.0)
    mat_shell = magnetite(20.0)
    model = FerroFEM(mesh, mat_core, use_demag=True, materials_by_subdomain={1: mat_core, 2: mat_shell})

    rng = np.random.default_rng(22)
    m = normalize(rng.normal(size=(mesh.n_nodes, 3)))
    v = rng.normal(size=(mesh.n_nodes, 3)); v /= np.linalg.norm(v)
    w = rng.normal(size=(mesh.n_nodes, 3)); w /= np.linalg.norm(w)

    # Exact adjoint of Ms-weighted demag operator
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

    print(
        f"[Fe-Core/Fe3O4-Shell] n_core={(mesh.subdomains==1).sum()}, n_shell={(mesh.subdomains==2).sum()}, "
        f"adj={adj_err:.2e}, grad_fd={grad_err:.2e}, ehvp_fd={hvp_err:.2e}, rsym={rsym:.2e}"
    )
    assert adj_err < 1e-13
    assert grad_err < 1e-8
    assert hvp_err < 1e-8
    assert rsym < 1e-14


if __name__ == "__main__":
    test_single_phase_equivalence()
    test_fe_core_magnetite_shell_hvp()
    print("ALL MULTI-PHASE / CORE-SHELL TESTS PASSED!")
