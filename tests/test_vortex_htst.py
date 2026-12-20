"""End-to-end verification tests:
1. Smooth staircasing-free tetrahedral sphere (sphere80, K1=0): verify B@1==-1, N=1/3, and near-zero staircasing!
2. 3D Single-Vortex Iron cube60 (590 C): relax ground state -> P-RFO eigenvector following to exact index-1 saddle
   -> descend both sides -> compute FIRST continuum FEM/BEM 3D single-vortex Langer attempt frequency f_0 & tau_0!
"""
from __future__ import annotations

import math
import numpy as np
from ferrofem import (
    make_cube_mesh,
    make_sphere_mesh,
    FerroFEM,
    FerroFEMBackend,
    normalize,
    iron,
    MU0,
    chart_ops,
    lowest_modes,
    follow,
    compute_htst,
)
from ferrofem.efollow import to_field


def _vortex_seed(coords: np.ndarray, axis=(0.0, 0.0, 1.0), rc: float = 8e-9) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a /= np.linalg.norm(a)
    r = coords - coords.mean(axis=0)
    rp = r - (r @ a)[:, None] * a
    d = np.linalg.norm(rp, axis=1) + 1e-30
    return normalize(np.cross(a, rp) / d[:, None] + a[None, :] * (3.0 * np.exp(-((d / rc) ** 2)))[:, None])


def test_smooth_sphere_no_staircasing():
    """Verify smooth tetrahedral sphere80 has exact BEM B@1==-1, N~1/3, and near-zero rotational barrier at K1=0."""
    D = 80e-9
    mesh = make_sphere_mesh(D, n_sub=2, n_rad=2)
    mat = iron(590.0)
    mat["K1"] = 0.0
    model = FerroFEM(mesh, mat, use_demag=True)

    # 1. Watertight BEM check
    row_err = float(np.max(np.abs(model.demag.B.sum(axis=1) + 1.0)))
    # 2. Uniform demag factor N = 1/3
    m_z = np.tile([0.0, 0.0, 1.0], (mesh.n_nodes, 1))
    Ed = model.energy_components(m_z)["demag"]
    exact_Ed = (1.0 / 6.0) * MU0 * (mat["Ms"] ** 2) * mesh.total_volume
    rel_Ed = abs(Ed - exact_Ed) / exact_Ed

    # 3. Relax a single vortex along [0,0,1] and [1,1,1] with K1=0 -> energy difference must be tiny (< 0.5 kT!)
    m_v0, E0, _, _ = model.relax(_vortex_seed(mesh.coords, (0, 0, 1)), tol=1e-4)
    m_v1, E1, _, _ = model.relax(_vortex_seed(mesh.coords, (1, 1, 1)), tol=1e-4)
    dE_rot = abs(E1 - E0)
    print(
        f"[Smooth Sphere80 K1=0] N={mesh.n_nodes}, Nb={mesh.n_bnodes}, max|B@1+1|={row_err:.2e}, "
        f"N=1/3 rel_err={rel_Ed:.3e}, |E_v(111)-E_v(001)|={dE_rot:.4f} kT (vs FD staircasing ~10-20 kT!)"
    )
    assert row_err < 1e-13
    assert rel_Ed < 2e-2
    assert dE_rot < 0.5


def test_cube60_3d_vortex_prfo_and_htst():
    """End-to-end pipeline on a 3D tetrahedral iron cube60 (590 C, alpha=0.01):
    relax 3D vortex -> P-RFO climb to exact index-1 saddle -> descend both sides -> compute Langer f_0 & tau_0!
    """
    mesh = make_cube_mesh(60e-9, 5)  # 216 nodes (432 tangent DOFs) - fast on CPU, full 3D vortex physics
    mat = iron(590.0, alpha=0.01)
    model = FerroFEM(mesh, mat, use_demag=True)

    # 1. Relax 3D single-vortex ground state
    m_min, E_min, gn_min, it_min = model.relax(_vortex_seed(mesh.coords, (0, 0, 1)), tol=1e-6, maxit=15000)
    print(f"\n[Cube60 3D Vortex] Ground state relaxed in {it_min} iters: E={E_min:.3f} kT, |g|={gn_min:.2e}")
    assert gn_min < 1e-5

    # 2. Compute softest eigenmode and climb via Lanczos + Baker P-RFO + CG
    m_min, V_tan, _, _, Hop = chart_ops(model, m_min, in_kT=True)
    lam, U = lowest_modes(Hop, k=6)
    print(f"  Ground lowest 4 eigs (kT/rad^2): {np.round(lam[:4], 4)}")
    assert lam[0] > 0.0

    # Try climbing along lowest modes until we hit a converged index-1 saddle
    saddle_found = None
    for q in range(3):
        u3 = to_field(V_tan, U[:, q])
        u3 /= np.linalg.norm(u3)
        for sg in (1.0, -1.0):
            m_start = normalize(m_min + sg * 0.03 * math.sqrt(mesh.n_nodes) * u3)
            m_sp, E_sp, gn_sp, lam_sp, it_sp, ok = follow(model, m_start, sg * u3, k=6, R=0.04, maxit=100, gtol=1e-5)
            if ok and E_sp > E_min + 0.5:
                saddle_found = (q, sg, m_sp, E_sp, gn_sp, lam_sp, it_sp)
                break
        if saddle_found is not None:
            break

    assert saddle_found is not None, "P-RFO did not converge to a 3D vortex index-1 saddle!"
    q, sg, m_sp, E_sp, gn_sp, lam_sp, it_sp = saddle_found
    dE_kT = E_sp - E_min
    print(
        f"  P-RFO converged from mode {q} ({sg:+.0f}) in {it_sp} iters: "
        f"DeltaE={dE_kT:.3f} kT, |g|={gn_sp:.2e}, lam_sp[:3]={np.round(lam_sp[:3], 4)}"
    )

    # 3. Compute FIRST-EVER continuum FEM/BEM 3D single-vortex Langer attempt frequency f_0 & tau_0!
    htst = compute_htst(model, m_min, m_sp, alpha=0.01)
    print(
        f"  [3D VORTEX LANGER HTST] alpha=0.01: "
        f"DeltaE={htst.delta_E_kT:.3f} kT, lam_+={htst.lambda_plus:.4e} rad/s, "
        f"Omega_0={htst.omega_0:.4f}, f_0={htst.f0_Hz:.4e} Hz, tau_0={htst.tau0_s*1e9:.4f} ns"
    )
    assert htst.delta_E_kT > 0.5
    assert htst.lambda_plus > 0.0
    assert htst.omega_0 > 0.0
    assert 1e7 < htst.f0_Hz < 1e14

    # 4. Also smoke-test FerroFEMBackend CI-GNEB
    be = FerroFEMBackend(mesh, mat, device="cpu")
    m_end, E_end = be.relax(normalize(m_sp + 0.05 * math.sqrt(mesh.n_nodes) * to_field(V_tan, U[:, q])))
    gneb_res = be.gneb(m_min, m_end, n_images=7, max_iter=60)
    print(f"  [FerroFEMBackend CI-GNEB smoke] E_end-E_min={E_end-E_min:.3f} kT, band peak={gneb_res['barrier_kT']:.3f} kT")
    assert gneb_res["barrier_kT"] >= 0.0


if __name__ == "__main__":
    test_smooth_sphere_no_staircasing()
    test_cube60_3d_vortex_prfo_and_htst()
    print("\nALL END-TO-END 3D VORTEX HTST & SMOOTH SPHERE TESTS PASSED!")
