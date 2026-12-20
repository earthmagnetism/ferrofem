"""Cross-scale verification: compare continuum FEM-HTST against Moreno et al. (2025, PRB 112, 024429)
VAMPIRE atomistic tau_0(300 K) = 0.98 +/- 0.13 ns in the 16-30 nm magnetite overlap regime,
and verify mesh-refinement convergence of Omega_0(h) and lambda_+(h) with full magnetostatics."""
from __future__ import annotations

import math
import numpy as np
from ferrofem import make_cube_mesh, FerroFEM, compute_htst


def test_moreno_2025_overlap():
    """Compare FEM-HTST at 300 K (Kc = -1.1e4 J/m^3, Ms = 4.8e5 A/m, alpha = 0.063) with Moreno et al. (2025).

    Note: Each <111> minimum has 3 equivalent <110> escape saddles, so total IHD escape rate is
    f0_total = 3 * f0_single_saddle (and tau0_IHD = 1 / f0_total, tau0_single = 1 / f0_single_saddle).
    """
    Ms = 4.8e5
    K1 = -1.1e4
    alpha = 0.063
    mat = {"Ms": Ms, "A": 1.33e-11, "K1": K1, "K2": 0.0, "alpha": alpha, "T_K": 300.0}

    print("\n[Moreno 2025 VAMPIRE Overlap] Magnetite 300 K (K1=-1.1e4 J/m^3, alpha=0.063):")
    print("  Moreno et al. (2025) VAMPIRE atomistic result: tau_0(300 K) = 0.98 +/- 0.13 ns")
    for D_nm in (16.0, 24.0):
        # Equivalent-volume cube edge for ESVD D_nm
        L = D_nm * 1e-9 * ((math.pi / 6.0) ** (1.0 / 3.0))
        mesh = make_cube_mesh(L, 3)
        for use_demag in (False, True):
            model = FerroFEM(mesh, mat, use_demag=use_demag)
            m_min = np.tile(np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), (mesh.n_nodes, 1))
            m_sp = np.tile(np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), (mesh.n_nodes, 1))
            res = compute_htst(model, m_min, m_sp, alpha=alpha)
            tau0_1sad_ns = res.tau0_s * 1e9
            tau0_3sad_ns = (res.tau0_s / 3.0) * 1e9
            tag = "with-demag" if use_demag else "no-demag  "
            print(
                f"  ESVD={D_nm:4.1f} nm ({tag}): DeltaE={res.delta_E_kT:5.2f} kT, "
                f"Omega_0={res.omega_0:.4f}, tau0(1-sad)={tau0_1sad_ns:.3f} ns, tau0(3-sad IHD)={tau0_3sad_ns:.3f} ns"
            )
            # Order-of-magnitude and physical range check against Moreno et al. (2025) ~1 ns
            assert 0.2 < tau0_3sad_ns < 2.0
            assert 0.5 < tau0_1sad_ns < 3.0


def test_mesh_convergence_with_demag():
    """Verify Omega_0(h) and lambda_+(h) converge smoothly as mesh is refined with full FEM/BEM demag."""
    L = 20e-9
    mat = {"Ms": 4.8e5, "A": 1.33e-11, "K1": -1.1e4, "K2": 0.0, "alpha": 0.063, "T_K": 300.0}
    print("\n[Mesh Convergence with Full FEM/BEM Demag] 20 nm Magnetite Cube:")
    prev = None
    for n in (2, 3, 4):
        mesh = make_cube_mesh(L, n)
        model = FerroFEM(mesh, mat, use_demag=True)
        m_min = np.tile(np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), (mesh.n_nodes, 1))
        m_sp = np.tile(np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), (mesh.n_nodes, 1))
        res = compute_htst(model, m_min, m_sp, alpha=0.063)
        print(
            f"  n={n} (N={mesh.n_nodes:3d}, 2N={2*mesh.n_nodes:3d}): "
            f"DeltaE={res.delta_E_kT:.4f} kT, lam_+={res.lambda_plus:.5e}, Omega_0={res.omega_0:.6f}, f0={res.f0_Hz:.5e} Hz"
        )
        if prev is not None:
            rel_f0 = abs(res.f0_Hz - prev.f0_Hz) / prev.f0_Hz
            rel_lam = abs(res.lambda_plus - prev.lambda_plus) / prev.lambda_plus
            assert rel_lam < 0.01, f"lambda_+ mesh jump too large: {rel_lam}"
            assert rel_f0 < 0.04, f"f0 mesh jump too large: {rel_f0}"
        prev = res


if __name__ == "__main__":
    test_moreno_2025_overlap()
    test_mesh_convergence_with_demag()
    print("\nALL MORENO OVERLAP & MESH CONVERGENCE TESTS PASSED!")
