"""Verification test: exact match of 3D tetrahedral FEM Langer HTST against analytical biaxial
(Coffey/Brown/Langer) and cubic SD formulas across Gilbert damping alpha."""
from __future__ import annotations

import math
import numpy as np
from ferrofem import make_cube_mesh, FerroFEM, compute_htst, compute_lambda_plus, GAMMA_E


def _analytic_biaxial_langer(Ms: float, Ku: float, Ku2: float, alpha: float) -> tuple[float, float, float]:
    """Exact Langer IHD formula for E(m)/V = -Ku m_z^2 + Ku2 m_y^2 (easy +/-z, saddle +/-x).

    At minimum (0,0,1): curvatures/V = (2*Ku, 2*(Ku + Ku2)).
    At saddle  (1,0,0): curvatures/V = (2*Ku2, -2*Ku).
    """
    omega_0 = math.sqrt((Ku + Ku2) / Ku2)
    k1 = 2.0 * Ku2 / Ms      # positive transverse curvature (T)
    k2 = 2.0 * Ku / Ms       # unstable curvature magnitude (T)
    lam_plus = (GAMMA_E / (2.0 * (1.0 + alpha**2))) * (
        alpha * (k2 - k1) + math.sqrt((alpha * (k2 - k1)) ** 2 + 4.0 * (1.0 + alpha**2) * k1 * k2)
    )
    f0 = (lam_plus / (2.0 * math.pi)) * omega_0
    return lam_plus, omega_0, f0


def test_biaxial_sd_exact():
    """Multi-node 3D tetrahedral FEM in the rigid-macrospin limit (L << l_ex) matches Brown/Coffey to < 0.5%."""
    mesh = make_cube_mesh(1e-9, 3)  # 64 nodes = 128 DOFs, rigid-macrospin limit (2 A q_1^2 >> Ku)
    Ms = 4.8e5
    Ku = 2.0e4
    Ku2 = 5.0e4
    mat = {"Ms": Ms, "A": 1.33e-11, "K1": 0.0, "K2": 0.0, "Ku": Ku, "Ku2": Ku2, "T_K": 300.0}
    model = FerroFEM(mesh, mat, use_demag=False)

    m_min = np.tile([0.0, 0.0, 1.0], (mesh.n_nodes, 1))
    m_sp = np.tile([1.0, 0.0, 0.0], (mesh.n_nodes, 1))

    for alpha in (0.01, 0.05, 0.1, 0.5):
        res = compute_htst(model, m_min, m_sp, alpha=alpha)
        lam_ana, om_ana, f0_ana = _analytic_biaxial_langer(Ms, Ku, Ku2, alpha)
        err_lam = abs(res.lambda_plus - lam_ana) / lam_ana
        err_om = abs(res.omega_0 - om_ana) / om_ana
        err_f0 = abs(res.f0_Hz - f0_ana) / f0_ana

        # Also check matrix-free subspace-projected lambda_+ matches dense lambda_+
        lam_mf = compute_lambda_plus(model, m_sp, alpha=alpha, H_sp_dense=None)
        err_mf = abs(lam_mf - res.lambda_plus) / res.lambda_plus

        print(
            f"[Biaxial SD alpha={alpha:4.2f}] f0={res.f0_Hz:.6e} Hz (ana={f0_ana:.6e}, rel={err_f0:.2e}), "
            f"omega_0 rel={err_om:.2e}, lam_+ rel={err_lam:.2e}, mf_proj rel={err_mf:.2e}"
        )
        assert err_lam < 1e-10
        assert err_om < 5e-3
        assert err_f0 < 5e-3
        assert err_mf < 1e-10


def test_cubic_sd_exact():
    """Cubic magnetite (K1 < 0, <111> min -> <110> saddle) in rigid-macrospin limit matches Omega_0 = 4/(3*sqrt(2))."""
    mesh = make_cube_mesh(1e-9, 3)
    Ms = 4.8e5
    K1 = -1.1e4
    alpha = 0.063
    mat = {"Ms": Ms, "A": 1.33e-11, "K1": K1, "K2": 0.0, "alpha": alpha, "T_K": 300.0}
    model = FerroFEM(mesh, mat, use_demag=False)

    m_min = np.tile(np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), (mesh.n_nodes, 1))
    m_sp = np.tile(np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), (mesh.n_nodes, 1))

    res = compute_htst(model, m_min, m_sp, alpha=alpha)
    om_ana = 4.0 / (3.0 * math.sqrt(2.0))
    k1 = 2.0 * abs(K1) / Ms
    k2 = 1.0 * abs(K1) / Ms
    lam_ana = (GAMMA_E / (2.0 * (1.0 + alpha**2))) * (
        alpha * (k2 - k1) + math.sqrt((alpha * (k2 - k1)) ** 2 + 4.0 * (1.0 + alpha**2) * k1 * k2)
    )
    f0_ana = (lam_ana / (2.0 * math.pi)) * om_ana
    err_f0 = abs(res.f0_Hz - f0_ana) / f0_ana
    print(
        f"[Cubic SD Magnetite] f0(1-saddle)={res.f0_Hz:.6e} Hz (ana={f0_ana:.6e}, rel={err_f0:.2e}), "
        f"omega_0={res.omega_0:.6f} (ana={om_ana:.6f})"
    )
    assert err_f0 < 1e-3


if __name__ == "__main__":
    test_biaxial_sd_exact()
    test_cubic_sd_exact()
    print("\nALL BROWN / COFFEY ANALYTICAL HTST TESTS PASSED!")
