"""Verification tests: exact adjoint, uniform-cube N=1/3 demag factor, gradient & Euclidean/Riemannian HVP vs FD."""
from __future__ import annotations

import time
import numpy as np
from ferrofem import make_cube_mesh, read_pat, FerroFEM, normalize, tangent_basis, iron, magnetite, MU0

from reference_files import TO100_PAT, V120_PAT


def test_uniform_cube_demag_exact():
    """For a uniformly magnetized cube, cubic symmetry gives N_x = N_y = N_z = 1/3 -> E_d = (1/6) mu0 Ms^2 V."""
    L = 60e-9
    mat = iron(590.0)
    exact_Ed = (1.0 / 6.0) * MU0 * (mat["Ms"] ** 2) * (L ** 3)
    errs = []
    for n in (4, 8):
        mesh = make_cube_mesh(L, n)
        model = FerroFEM(mesh, mat)
        m = np.tile([0.0, 0.0, 1.0], (mesh.n_nodes, 1))
        comps = model.energy_components(m)
        rel_err = abs(comps["demag"] - exact_Ed) / exact_Ed
        errs.append(rel_err)
        print(f"[Uniform Cube n={n}] E_d={comps['demag']:.6e} J, exact={exact_Ed:.6e} J, rel_err={rel_err:.4e}")
        assert comps["exchange"] < 1e-30
    assert errs[1] < errs[0] and errs[1] < 0.03, f"Cube demag not converging: {errs}"


def _check_adjoint_and_hvp(name: str, mesh, mat: dict):
    model = FerroFEM(mesh, mat, symmetrize_demag=True)
    rng = np.random.default_rng(123)
    m = normalize(rng.normal(size=(mesh.n_nodes, 3)))
    v = rng.normal(size=(mesh.n_nodes, 3))
    w = rng.normal(size=(mesh.n_nodes, 3))
    v /= np.linalg.norm(v)
    w /= np.linalg.norm(w)

    # 1. Exact adjoint check: <v, A_d w> == <w, A_d^T v>
    Aw = model.demag.apply_forward(w)
    ATv = model.demag.apply_adjoint(v)
    lhs = float(np.sum(v * Aw))
    rhs = float(np.sum(w * ATv))
    adj_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)

    # Measure collocation asymmetry |<v, (A_d - A_d^T) w>| / |<v, A_d w>|
    Av = model.demag.apply_forward(v)
    asym = abs(float(np.sum(w * Av)) - lhs) / max(abs(lhs), 1e-30)

    # 2. Euclidean gradient vs central finite difference (optimal step ~ eps_mach^(1/3) ~ 1e-5)
    eps_g = 1e-5
    E0, g0 = model.eg(m, in_kT=True)
    Ep, _ = model.eg(m + eps_g * v, in_kT=True)
    Em, _ = model.eg(m - eps_g * v, in_kT=True)
    fd_dir = (Ep - Em) / (2.0 * eps_g)
    ana_dir = float(np.sum(g0 * v))
    grad_err = abs(fd_dir - ana_dir) / max(abs(ana_dir), 1e-30)

    # 3. Euclidean HVP vs central finite difference of gradient
    eps_h = 1e-6
    _, gp = model.eg(m + eps_h * v, in_kT=True)
    _, gm = model.eg(m - eps_h * v, in_kT=True)
    hvp_fd = (gp - gm) / (2.0 * eps_h)
    hvp_ana = model.hess_euclid(m, v, in_kT=True)
    hvp_err = float(np.linalg.norm(hvp_ana - hvp_fd) / np.linalg.norm(hvp_ana))

    # 4. Riemannian HVP vs central finite difference of tangent-projected gradient + exact symmetry
    V_tan = tangent_basis(m)
    x = rng.normal(size=2 * mesh.n_nodes)
    y = rng.normal(size=2 * mesh.n_nodes)
    x /= np.linalg.norm(x)
    y /= np.linalg.norm(y)
    Hx = model.riemann_hvp(m, V_tan, x, g_euclid=g0, in_kT=True)
    Hy = model.riemann_hvp(m, V_tan, y, g_euclid=g0, in_kT=True)
    riem_sym = abs(float(y @ Hx) - float(x @ Hy)) / max(abs(float(y @ Hx)), 1e-30)

    fx = np.einsum("nak,nk->na", V_tan, x.reshape(-1, 2))
    eps_r = 1e-6
    mp = normalize(m + eps_r * fx)
    mm = normalize(m - eps_r * fx)
    _, g_ep = model.eg(mp, in_kT=True)
    _, g_em = model.eg(mm, in_kT=True)
    gt_p = g_ep - np.sum(g_ep * mp, axis=1, keepdims=True) * mp
    gt_m = g_em - np.sum(g_em * mm, axis=1, keepdims=True) * mm
    riem_fd = np.einsum("nak,na->nk", V_tan, (gt_p - gt_m) / (2.0 * eps_r)).ravel()
    riem_err = float(np.linalg.norm(Hx - riem_fd) / np.linalg.norm(Hx))

    # Timing benchmark (CPU LU)
    t0 = time.perf_counter()
    for _ in range(10):
        model.eg(m, in_kT=True)
    dt_eg_ms = (time.perf_counter() - t0) / 10.0 * 1e3

    print(
        f"[HVP] {name:14s} (N={mesh.n_nodes:4d}): "
        f"adj={adj_err:.2e}, asym={asym:.2e}, grad_fd={grad_err:.2e}, "
        f"ehvp_fd={hvp_err:.2e}, rhvp_fd={riem_err:.2e}, rsym={riem_sym:.2e}, eg={dt_eg_ms:.2f} ms"
    )
    assert adj_err < 1e-13
    assert grad_err < 1e-7
    assert hvp_err < 1e-7
    assert riem_err < 1e-7
    assert riem_sym < 1e-13


def test_all_hvp():
    _check_adjoint_and_hvp("cube60_n6", make_cube_mesh(60e-9, 6), iron(590.0))
    if TO100_PAT.exists():
        _check_adjoint_and_hvp("to_100nm.pat", read_pat(TO100_PAT), magnetite(20.0))
    if V120_PAT.exists():
        _check_adjoint_and_hvp("V120_mesh.pat", read_pat(V120_PAT), iron(590.0))


if __name__ == "__main__":
    test_uniform_cube_demag_exact()
    test_all_hvp()
    print("\nALL HVP & ADJOINT TESTS PASSED!")
