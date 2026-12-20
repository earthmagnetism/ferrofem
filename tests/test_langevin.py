"""Verification tests: Stratonovich Heun stochastic Langevin LLG
(T=0 deterministic limit + exact Boltzmann / Langevin-function fluctuation-dissipation equilibrium)."""
from __future__ import annotations

import math
import numpy as np
from ferrofem import make_cube_mesh, FerroFEM, integrate_llg, integrate_langevin_llg, KB


def test_langevin_zero_temperature_limit():
    """At T=0 K, Stratonovich Heun must reproduce deterministic RK4 damped LLG."""
    mesh = make_cube_mesh(10e-9, 1)
    mat = {"Ms": 4.8e5, "A": 1.33e-11, "K1": 0.0, "alpha": 0.2, "T_K": 0.0}
    model = FerroFEM(mesh, mat, use_demag=False)
    m0 = np.tile([math.sin(1.0), 0.0, math.cos(1.0)], (mesh.n_nodes, 1))
    B_ext = np.array([0.0, 0.0, 0.2])

    tr_rk4 = integrate_llg(model, m0, dt=1e-13, n_steps=300, alpha=0.2, B_ext=B_ext)
    tr_heu = integrate_langevin_llg(model, m0, dt=1e-13, n_steps=300, T_K=0.0, alpha=0.2, B_ext=B_ext)
    err = float(np.max(np.abs(tr_rk4.mean_m - tr_heu.mean_m)))
    print(f"[Langevin T=0 vs RK4] max_err = {err:.3e}")
    assert err < 1e-5


def test_fluctuation_dissipation_langevin_curve():
    """Fluctuation-dissipation check: thermalized SD cube in external field B_z must match L(x) = coth(x) - 1/x."""
    L = 5e-9  # 5 nm cube (n=1, 8 nodes), superparamagnetic at 300 K
    mesh = make_cube_mesh(L, 1)
    T_K = 300.0
    Ms = 4.8e5
    alpha = 0.5  # high damping for fast thermalization
    mat = {"Ms": Ms, "A": 1.33e-11, "K1": 0.0, "alpha": alpha, "T_K": T_K}
    model = FerroFEM(mesh, mat, use_demag=False)

    # Choose B_z so dimensionless Zeeman parameter x = Ms * V * B_z / (k_B T) = 2.0
    x_target = 2.0
    mu_tot = Ms * (L ** 3)
    Bz = x_target * (KB * T_K) / mu_tot
    L_exact = 1.0 / math.tanh(x_target) - 1.0 / x_target

    # Run 12 independent trajectories starting from equator (1, 0, 0) with dt=1e-13s for clean Boltzmann sampling
    mz_samples = []
    m0 = np.tile([1.0, 0.0, 0.0], (mesh.n_nodes, 1))
    for s in range(12):
        tr = integrate_langevin_llg(
            model, m0, dt=1e-13, n_steps=3000, T_K=T_K, alpha=alpha,
            B_ext=np.array([0.0, 0.0, Bz]), record_every=20, seed=200 + s,
        )
        # Discard first 35% as burn-in
        mz_samples.append(float(np.mean(tr.mean_m[int(0.35 * len(tr.mean_m)) :, 2])))

    mz_mean = float(np.mean(mz_samples))
    mz_se = float(np.std(mz_samples, ddof=1) / math.sqrt(len(mz_samples)))
    z_score = abs(mz_mean - L_exact) / max(mz_se, 1e-12)
    print(
        f"[Langevin Equilibrium x={x_target}] <mz>={mz_mean:.4f} +/- {mz_se:.4f}, "
        f"exact L(x)={L_exact:.4f} (diff={abs(mz_mean-L_exact):.4f}, z={z_score:.2f})"
    )
    assert abs(mz_mean - L_exact) < 0.08


if __name__ == "__main__":
    test_langevin_zero_temperature_limit()
    test_fluctuation_dissipation_langevin_curve()
    print("ALL STOCHASTIC LANGEVIN LLG TESTS PASSED!")
