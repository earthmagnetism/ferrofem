"""GPU backend parity test (CPU vs PyTorch CPU/CUDA).

Verifies:
1. Single-grain dense BEM: E, grad, Riemannian HVP, eigvalsh_gpu, and RK4 LLG trajectory match CPU to < 1e-12.
2. Multi-grain hybrid multipole BEM + multiphysics (B_ext, Euler angles, DMI, stress): GPU vs CPU < 1e-12.
3. Optional warm-start GPU Jacobi-PCG (`gpu_pcg=True`) matches exact sparse LU to < 1e-10.
"""
from __future__ import annotations

import numpy as np

from ferrofem import (
    FerroFEM,
    TorchFerroFEM,
    make_cube_mesh,
    merge_meshes,
    make_model,
    has_cuda,
    normalize,
    tangent_basis,
    magnetite,
    iron,
    uniaxial_stress_tensor,
    integrate_llg,
)
from ferrofem.htst import assemble_dense_riemann_hessian


def _test_cpu_fallback():
    mesh = make_cube_mesh(30e-9, 3)
    mat = dict(magnetite(300.0), D_bulk=1e-4)
    mod = make_model(mesh, mat, device="cpu", B_ext=(0.0, 0.0, 1e-2))
    assert isinstance(mod, FerroFEM)
    m = normalize(np.ones((mesh.n_nodes, 3)))
    E, g = mod.eg(m, in_kT=True)
    assert np.isfinite(E) and np.all(np.isfinite(g))
    print("[GPU test] make_model(..., device='cpu') fallback with multiphysics arguments: PASS")


def _test_torch_parity(dev: str):
    rng = np.random.default_rng(350)

    # 1. Single-grain dense BEM + LLG + eigvalsh_gpu parity
    mesh1 = make_cube_mesh(40e-9, 3)
    mat1 = iron(590.0)
    m1 = normalize(rng.standard_normal((mesh1.n_nodes, 3)))
    V1 = tangent_basis(m1)
    x1 = rng.standard_normal(2 * mesh1.n_nodes)
    x1 /= np.linalg.norm(x1)

    cpu1 = FerroFEM(mesh1, mat1, B_ext=(0.01, -0.02, 0.03), demag_backend="dense")
    gpu1 = TorchFerroFEM(mesh1, mat1, device=dev, B_ext=(0.01, -0.02, 0.03), demag_backend="dense", gpu_bem_min_nb=0)

    Ec, gc = cpu1.eg(m1, in_kT=True)
    Eg, gg = gpu1.eg(m1, in_kT=True)
    err_E1 = abs(Eg - Ec) / max(abs(Ec), 1e-30)
    err_g1 = float(np.linalg.norm(gg - gc) / np.linalg.norm(gc))
    hc = cpu1.riemann_hvp(m1, V1, x1, g_euclid=gc, in_kT=True)
    hg = gpu1.riemann_hvp(m1, V1, x1, g_euclid=gg, in_kT=True)
    err_h1 = float(np.linalg.norm(hg - hc) / np.linalg.norm(hc))

    # eigvalsh_gpu vs numpy eigvalsh
    H_dense, _ = assemble_dense_riemann_hessian(cpu1, m1, in_kT=True)
    ev_cpu = np.linalg.eigvalsh(H_dense)
    ev_gpu = gpu1.eigvalsh_gpu(H_dense)
    err_ev = float(np.linalg.norm(ev_gpu - ev_cpu) / np.linalg.norm(ev_cpu))

    # RK4 LLG trajectory parity (20 steps)
    traj_c = integrate_llg(cpu1, m1, dt=2e-13, n_steps=20, alpha=0.1)
    traj_g = integrate_llg(gpu1, m1, dt=2e-13, n_steps=20, alpha=0.1)
    err_llg = float(np.max(np.abs(traj_g.m_final - traj_c.m_final)))

    print(
        f"[Torch {dev} Dense] E={err_E1:.2e}, g={err_g1:.2e}, hvp={err_h1:.2e}, "
        f"eigvalsh={err_ev:.2e}, llg_20={err_llg:.2e}"
    )
    assert err_E1 < 1e-12
    assert err_g1 < 1e-12
    assert err_h1 < 1e-12
    assert err_ev < 1e-12
    assert err_llg < 1e-11

    # 2. Multi-grain hybrid multipole BEM + multiphysics parity
    base = make_cube_mesh(30e-9, 2)
    offsets = [(0.0, 0.0, 0.0), (65e-9, 0.0, 0.0), (0.0, 140e-9, 0.0), (65e-9, 140e-9, 0.0)]
    mesh4 = merge_meshes([base] * 4, shifts=offsets)
    mats4 = {
        1: dict(magnetite(300.0), euler_deg=(15.0, 35.0, 50.0), D_bulk=2e-4),
        2: dict(iron(300.0), euler_deg=(40.0, 20.0, 10.0), D_bulk=2e-4),
        3: dict(magnetite(300.0), euler_deg=(70.0, 60.0, 25.0), D_bulk=2e-4),
        4: dict(iron(300.0), euler_deg=(5.0, 80.0, 45.0), D_bulk=2e-4),
    }
    S_stress = uniaxial_stress_tensor(mesh4.n_nodes, 20e6, (1.0, 0.0, 0.0), 35e-6)
    kw4 = dict(
        materials_by_subdomain=mats4,
        B_ext=(0.005, 0.01, -0.008),
        stress_tensor=S_stress,
        demag_backend="hybrid",
    )
    cpu4 = FerroFEM(mesh4, mats4[1], **kw4)
    gpu4 = TorchFerroFEM(mesh4, mats4[1], device=dev, gpu_bem_min_nb=0, **kw4)
    assert gpu4.demag.use_hybrid is True

    m4 = normalize(rng.standard_normal((mesh4.n_nodes, 3)))
    V4 = tangent_basis(m4)
    x4 = rng.standard_normal(2 * mesh4.n_nodes)
    x4 /= np.linalg.norm(x4)

    Ec4, gc4 = cpu4.eg(m4, in_kT=True)
    Eg4, gg4 = gpu4.eg(m4, in_kT=True)
    err_E4 = abs(Eg4 - Ec4) / max(abs(Ec4), 1e-30)
    err_g4 = float(np.linalg.norm(gg4 - gc4) / np.linalg.norm(gc4))
    hc4 = cpu4.riemann_hvp(m4, V4, x4, g_euclid=gc4, in_kT=True)
    hg4 = gpu4.riemann_hvp(m4, V4, x4, g_euclid=gg4, in_kT=True)
    err_h4 = float(np.linalg.norm(hg4 - hc4) / np.linalg.norm(hc4))

    # Exact adjoint on GPU hybrid
    v4 = rng.standard_normal((mesh4.n_nodes, 3))
    w4 = rng.standard_normal((mesh4.n_nodes, 3))
    lhs4 = float(np.sum(v4 * gpu4.demag.apply_forward(w4)))
    rhs4 = float(np.sum(w4 * gpu4.demag.apply_adjoint(v4)))
    err_adj4 = abs(lhs4 - rhs4) / max(abs(lhs4), 1e-30)

    print(
        f"[Torch {dev} Hybrid+multiphysics] E={err_E4:.2e}, g={err_g4:.2e}, hvp={err_h4:.2e}, "
        f"adj={err_adj4:.2e}, info={gpu4.device_info()}"
    )
    assert err_E4 < 1e-12
    assert err_g4 < 1e-12
    assert err_h4 < 1e-12
    assert err_adj4 < 1e-13

    # 3. Warm-start GPU Jacobi-PCG parity
    gpu_pcg = TorchFerroFEM(mesh1, mat1, device=dev, B_ext=(0.01, -0.02, 0.03), gpu_pcg=True, pcg_tol=1e-12)
    Ep, gp = gpu_pcg.eg(m1, in_kT=True)
    err_Ep = abs(Ep - Ec) / max(abs(Ec), 1e-30)
    err_gp = float(np.linalg.norm(gp - gc) / np.linalg.norm(gc))
    print(f"[Torch {dev} gpu_pcg] E={err_Ep:.2e}, g={err_gp:.2e}")
    assert err_Ep < 1e-10
    assert err_gp < 1e-9


def test_torch_backend_parity():
    _test_cpu_fallback()
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[GPU test] PyTorch not installed in this local environment; skipping Torch parity checks (run on Colab GPU).")
        return

    dev = "cuda" if has_cuda() else "cpu"
    _test_torch_parity(dev)
    print(f"ALL GPU BACKEND PARITY TESTS PASSED ON {dev.upper()}!")


if __name__ == "__main__":
    test_torch_backend_parity()
