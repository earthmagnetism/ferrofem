"""Verification tests: exact Larmor precession (alpha=0), analytical damped switching (alpha>0),
and Lyapunov monotonic energy decrease for a 3D vortex with full FEM/BEM demag."""
from __future__ import annotations

import math
import numpy as np
from ferrofem import make_cube_mesh, FerroFEM, normalize, iron, GAMMA_E
from ferrofem.gpu import make_model
from ferrofem.llg import integrate_llg


def test_larmor_precession_exact():
    """With alpha=0 and uniform B_ext = (0, 0, Bz), m must precess at omega_L = gamma_e * Bz and conserve energy."""
    mesh = make_cube_mesh(10e-9, 2)
    mat = {"Ms": 4.8e5, "A": 1.33e-11, "K1": 0.0, "K2": 0.0, "alpha": 0.0, "T_K": 300.0}
    model = make_model(mesh, mat, device="cpu", use_demag=False)

    Bz = 0.1  # Tesla -> omega_L = 1.76086e10 rad/s, period T_L ~ 356.8 ps
    omega_L = GAMMA_E * Bz
    T_L = 2.0 * math.pi / omega_L
    theta0 = math.radians(40.0)
    m0 = np.tile([math.sin(theta0), 0.0, math.cos(theta0)], (mesh.n_nodes, 1))

    # Explicit RK4 CFL for h=5 nm exchange is dt < ~0.5 ps, so use 1200 steps (dt ~ 0.3 ps)
    n_steps = 1200
    dt = T_L / n_steps
    traj = integrate_llg(model, m0, dt=dt, n_steps=n_steps, alpha=0.0, B_ext=np.array([0.0, 0.0, Bz]))

    # Compare against exact analytical precession m_x(t) = sin(theta0) cos(omega_L t), m_y(t) = sin(theta0) sin(omega_L t)
    t = traj.times_s
    mx_ana = math.sin(theta0) * np.cos(omega_L * t)
    my_ana = math.sin(theta0) * np.sin(omega_L * t)
    mz_ana = np.full_like(t, math.cos(theta0))
    pos_err = float(np.max(np.sqrt((traj.mean_m[:, 0] - mx_ana)**2 + (traj.mean_m[:, 1] - my_ana)**2 + (traj.mean_m[:, 2] - mz_ana)**2)))
    en_drift = float(np.max(np.abs(traj.energies_J - traj.energies_J[0])) / abs(traj.energies_J[0]))
    norm_err = float(np.max(np.abs(np.linalg.norm(traj.m_final, axis=1) - 1.0)))

    print(f"[LLG Larmor alpha=0] max_pos_err={pos_err:.3e}, rel_E_drift={en_drift:.3e}, |m|-1={norm_err:.2e}")
    assert pos_err < 1e-6
    assert en_drift < 1e-10
    assert norm_err < 1e-14


def test_damped_macrospin_switching():
    """With alpha > 0 and B_ext = (0, 0, Bz), tan(theta(t)/2) = tan(theta0/2) * exp(-alpha * gamma_e * Bz / (1+alpha^2) * t)."""
    mesh = make_cube_mesh(10e-9, 2)
    alpha = 0.2
    mat = {"Ms": 4.8e5, "A": 1.33e-11, "K1": 0.0, "K2": 0.0, "alpha": alpha, "T_K": 300.0}
    model = FerroFEM(mesh, mat, use_demag=False)

    Bz = 0.2
    theta0 = math.radians(120.0)
    m0 = np.tile([math.sin(theta0), 0.0, math.cos(theta0)], (mesh.n_nodes, 1))
    rate = (alpha * GAMMA_E * Bz) / (1.0 + alpha * alpha)
    t_end = 2.0 / rate
    n_steps = 1200
    dt = t_end / n_steps

    traj = integrate_llg(model, m0, dt=dt, n_steps=n_steps, alpha=alpha, B_ext=np.array([0.0, 0.0, Bz]))
    t = traj.times_s
    tan_half_ana = math.tan(theta0 / 2.0) * np.exp(-rate * t)
    cos_theta_ana = (1.0 - tan_half_ana**2) / (1.0 + tan_half_ana**2)
    mz_err = float(np.max(np.abs(traj.mean_m[:, 2] - cos_theta_ana)))
    print(f"[LLG Damped alpha={alpha}] max |mz - mz_ana| = {mz_err:.3e}")
    assert mz_err < 1e-6


def test_vortex_lyapunov_decay_with_demag():
    """On a 3D iron cube with full FEM/BEM demag, damped LLG must decrease total energy monotonically."""
    mesh = make_cube_mesh(60e-9, 4)
    model = FerroFEM(mesh, iron(590.0, alpha=0.5), use_demag=True)
    rng = np.random.default_rng(7)
    m0 = normalize(np.tile([0.2, 0.3, 0.9], (mesh.n_nodes, 1)) + 0.3 * rng.normal(size=(mesh.n_nodes, 3)))

    traj = integrate_llg(model, m0, dt=5e-14, n_steps=80, alpha=0.5)
    dE = np.diff(traj.energies_J)
    max_inc = float(np.max(dE))
    drop_kT = (traj.energies_J[0] - traj.energies_J[-1]) / model.kT
    print(f"[LLG 3D Demag Decay] E drop = {drop_kT:.2f} kT over 80 steps, max dE = {max_inc:.3e} J")
    assert drop_kT > 10.0
    assert max_inc <= 1e-14 * abs(traj.energies_J[0])


if __name__ == "__main__":
    test_larmor_precession_exact()
    test_damped_macrospin_switching()
    test_vortex_lyapunov_decay_with_demag()
    print("\nALL LLG & BACKEND TESTS PASSED!")
