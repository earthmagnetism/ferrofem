"""Verification: AFM (hematite), Ferrimag compensation, Mel'nikov-Meshkov turnover, Goldstone, and material presets."""
from __future__ import annotations

import math
import numpy as np

from ferrofem import (
    FerroFEM,
    GAMMA_E,
    make_cube_mesh,
    compute_htst,
    melnikov_meshkov_turnover,
    ferrimag_effective_params,
    hematite,
    titanomagnetite,
    pyrrhotite,
    greigite,
    permalloy,
    cobalt,
)


def test_melnikov_meshkov_turnover():
    """Verify exact asymptotic limits and monotonicity of Mel'nikov-Meshkov Upsilon(delta)."""
    # Small-delta limit: Upsilon(delta) / delta -> 1
    for d in (1e-6, 1e-4, 1e-3):
        u = melnikov_meshkov_turnover(d)
        rel = abs(u / d - 1.0)
        assert rel < 5e-2, f"Low-damping limit failed at delta={d}: U/d={u/d}"
    assert abs(melnikov_meshkov_turnover(1e-5) / 1e-5 - 1.0) < 5e-3

    # Large-delta IHD limit: Upsilon(delta) -> 1 (at delta=20, 1 - U ~ 1.7e-3; at delta=40, < 1e-4)
    assert abs(melnikov_meshkov_turnover(20.0) - 1.0) < 5e-3
    assert abs(melnikov_meshkov_turnover(40.0) - 1.0) < 1e-4
    assert melnikov_meshkov_turnover(100.0) == 1.0

    # Strict monotonicity across turnover regime
    ds = [1e-4, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 15.0]
    us = [melnikov_meshkov_turnover(d) for d in ds]
    assert all(us[i] < us[i + 1] for i in range(len(us) - 1))
    print(f"Mel'nikov-Meshkov turnover PASS: U(1e-4)/1e-4={us[0]/1e-4:.5f}, U(1.0)={melnikov_meshkov_turnover(1.0):.5f}, U(15)={us[-1]:.6f}")


def test_afm_hematite_analytical():
    """Verify 3D AFM Langer HTST on single-domain hematite (easy-plane Ku1_uni + basal 6-fold K3_hex) vs exact analytical formula."""
    mesh = make_cube_mesh(25e-9, 2)
    mat = hematite(TC=20.0, alpha=1e-3, H_E_T=900.0)
    # Increase basal K3_hex slightly to represent typical stressed sedimentary hematite
    mat["K3_hex"] = 500.0
    model = FerroFEM(mesh, mat, use_demag=False)

    # Energy density in basal plane (z=0): E/V = Ku1_uni*(1 - z^2) + K3_hex * cos(6*phi)
    # Minimum at phi = pi/6 (cos(6*phi) = -1), saddle at phi = 0 (cos(6*phi) = +1)
    # Exact curvatures per unit volume at saddle (1, 0, 0):
    #   d2e/dphi^2 = -36 * K3_hex   (unstable in-plane mode -> mu_0 = -36 * K3_hex)
    #   d2e/dtheta^2 = -2 * Ku1_uni (hard out-of-plane mode, positive since Ku1_uni < 0)
    phi_min = math.pi / 6.0
    m_min = np.tile([math.cos(phi_min), math.sin(phi_min), 0.0], (mesh.n_nodes, 1))
    m_sp = np.tile([1.0, 0.0, 0.0], (mesh.n_nodes, 1))

    res = compute_htst(model, m_min, m_sp, mode="afm")
    assert res.mode == "afm"

    # Analytical AFM unstable rate:
    mu0_exact = 36.0 * mat["K3_hex"]  # J/m^3
    omega_b2 = (GAMMA_E ** 2 * mat["H_E_T"] / mat["M_sub"]) * mu0_exact
    eta_half = 0.5 * mat["alpha"] * GAMMA_E * mat["H_E_T"]
    lam_exact = math.sqrt(eta_half ** 2 + omega_b2) - eta_half
    rel_lam = abs(res.lambda_plus - lam_exact) / lam_exact

    # Exact DeltaE = 2 * K3_hex * V
    dE_exact = 2.0 * mat["K3_hex"] * mesh.total_volume
    rel_dE = abs(res.delta_E_J - dE_exact) / dE_exact

    print(
        f"AFM Hematite HTST PASS: lam_err={rel_lam:.2e}, dE_err={rel_dE:.2e}, "
        f"f0={res.f0_Hz:.3e} Hz, tau0={res.tau0_s*1e12:.3f} ps"
    )
    assert rel_lam < 1e-11
    assert rel_dE < 1e-13
    # Exchange-enhanced hematite f0 must be in ~10^10 - 10^12 Hz (sub-ns / ps)
    assert res.f0_Hz > 1e10

    # Also verify turnover mode on low-damping hematite reduces f0 smoothly
    res_to = compute_htst(model, m_min, m_sp, mode="afm", regime="turnover")
    assert 0.0 < res_to.turnover_factor < 1.0
    assert abs(res_to.f0_Hz / res.f0_Hz - res_to.turnover_factor) < 1e-13
    print(f"AFM Turnover check PASS: Upsilon={res_to.turnover_factor:.4f}, f0_turnover={res_to.f0_Hz:.3e} Hz")


def test_ferrimag_and_goldstone():
    """Verify ferrimagnetic effective parameters near compensation and Goldstone volume scaling."""
    p_far = ferrimag_effective_params(5.0e5, 3.0e5, gamma1=GAMMA_E, gamma2=1.05 * GAMMA_E, alpha1=0.02, alpha2=0.04)
    p_near = ferrimag_effective_params(5.0e5, 4.7e5, gamma1=GAMMA_E, gamma2=1.05 * GAMMA_E, alpha1=0.02, alpha2=0.04)
    # Approaching angular-momentum compensation boosts effective damping alpha_eff dramatically
    assert p_near["alpha_eff"] > 3.0 * p_far["alpha_eff"]
    assert p_near["Ms_net"] == abs(5.0e5 - 4.7e5)

    # Test ferrimag mode and Goldstone volume scaling in compute_htst
    mesh = make_cube_mesh(15e-9, 2)
    mat = {"Ms": p_far["Ms_net"], "A": 1.0e-11, "K1": 0.0, "Ku1_uni": 2.0e4, "Ku2": 5.0e3, "alpha": p_far["alpha_eff"], "T_K": 300.0}
    model = FerroFEM(mesh, mat, use_demag=False)
    m_min = np.tile([0.0, 0.0, 1.0], (mesh.n_nodes, 1))
    m_sp = np.tile([1.0, 0.0, 0.0], (mesh.n_nodes, 1))

    r1 = compute_htst(model, m_min, m_sp, mode="ferrimag", gamma_e_eff=p_far["gamma_eff"])
    r2 = compute_htst(model, m_min, m_sp, mode="ferrimag", gamma_e_eff=2.0 * p_far["gamma_eff"])
    assert abs(r2.lambda_plus / r1.lambda_plus - 2.0) < 1e-12

    r_gold = compute_htst(model, m_min, m_sp, goldstone_vol_min=1.0, goldstone_vol_sp=2.0 * math.pi)
    assert abs(r_gold.omega_0 / r1.omega_0 - 2.0 * math.pi) < 1e-12
    print(f"Ferrimag & Goldstone PASS: alpha_eff(near/far)={p_near['alpha_eff']/p_far['alpha_eff']:.2f}x")


def test_material_library():
    """Verify all paleomagnetic & spintronic material presets return valid physical dicts."""
    mats = [
        hematite(20.0),
        hematite(500.0),
        titanomagnetite(0.6, 20.0),
        titanomagnetite(0.0, 20.0),
        pyrrhotite(20.0),
        greigite(20.0),
        permalloy(20.0),
        cobalt(20.0),
    ]
    for d in mats:
        assert d["Ms"] > 0.0 and d["A"] > 0.0 and d["T_K"] > 200.0
    # Above Curie temperature -> Ms == 0
    assert titanomagnetite(0.6, 200.0)["Ms"] == 0.0
    assert pyrrhotite(350.0)["Ms"] == 0.0
    print("Material library presets (hematite/TM/pyrrhotite/greigite/permalloy/cobalt) PASS")


def main():
    test_melnikov_meshkov_turnover()
    test_afm_hematite_analytical()
    test_ferrimag_and_goldstone()
    test_material_library()
    print("ALL GENERALIZED HTST & MATERIAL LIBRARY TESTS PASSED!")


if __name__ == "__main__":
    main()
