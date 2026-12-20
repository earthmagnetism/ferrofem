"""Verification tests: Lindholm analytical kernel (interior + exterior) vs 64x64 Gauss quadrature,
and full BEM matrix B solid-angle row-sum identity B @ 1 == 0 on convex and non-convex meshes."""

from pathlib import Path
import time
import tempfile
import numpy as np
from numpy.polynomial.legendre import leggauss
from ferrofem import make_cube_mesh, read_pat, lindholm_panel_weights, assemble_bem

from reference_files import TO100_PAT, V120_PAT


def _gauss_panel_weights(observer: np.ndarray, vertices: np.ndarray, nq: int = 64) -> np.ndarray:
    """Direct 2D Duffy-transformed Gauss-Legendre quadrature of (1/4pi) int phi_k ((y-x0).n) / |y-x0|^3 dS."""
    nodes, weights = leggauss(nq)
    u, v = np.meshgrid((nodes + 1.0) / 2.0, (nodes + 1.0) / 2.0, indexing="ij")
    # Duffy map: (u, v) in [0,1]^2 -> barycentric (1 - u - (1-u)v, u, (1-u)v)
    shape = np.stack([1.0 - u - (1.0 - u) * v, u, (1.0 - u) * v], axis=-1)
    y = shape @ vertices
    disp = y - observer
    area_vec = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])  # 2 * A * n_hat
    integrand = (disp @ area_vec) / (4.0 * np.pi * np.linalg.norm(disp, axis=-1) ** 3)
    w2d = np.outer(weights, weights) / 4.0 * (1.0 - u)
    return np.einsum("ij,ijk->k", w2d * integrand, shape)


def test_lindholm_vs_gauss_both_sides():
    """Verify exact sign and magnitude on BOTH interior (h > 0) and exterior (h < 0) observers."""
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.1, 0.7, 0.0]], dtype=np.float64)
    # Normal is +z: interior side has z < 0 (h = (p1-x0).n = -z > 0); exterior side has z > 0 (h < 0)
    for label, obs in [
        ("interior (h>0)", np.array([0.05, 0.08, -0.25])),
        ("exterior (h<0)", np.array([0.05, 0.08, +0.25])),
        ("off-panel interior", np.array([1.3, -0.4, -0.6])),
        ("off-panel exterior", np.array([-0.5, 1.2, +0.4])),
    ]:
        w_ana = lindholm_panel_weights(obs, verts[0], verts[1], verts[2])
        w_num = _gauss_panel_weights(obs, verts, nq=64)
        err = float(np.max(np.abs(w_ana - w_num)))
        print(f"[Lindholm vs Gauss64] {label:20s}: max_err = {err:.3e}")
        assert err < 1e-14, f"Mismatch on {label}: ana={w_ana}, num={w_num}, err={err}"


def _check_bem_mesh(name: str, mesh, test_cache: bool = False):
    t0 = time.perf_counter()
    B = assemble_bem(mesh)
    dt = time.perf_counter() - t0
    row_sum_err = float(np.max(np.abs(B.sum(axis=1) + 1.0)))
    print(f"[BEM] {name:14s}: Nb={mesh.n_bnodes:4d}, Nf={mesh.n_faces:4d}, time={dt:.3f}s, max|B@1 + 1|={row_sum_err:.3e}")
    assert row_sum_err < 1e-12, f"B @ 1 != -1 on {name}: {row_sum_err}"

    if test_cache:
        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "bem_cache.npz"
            B1 = assemble_bem(mesh, cache_path=cp)
            t1 = time.perf_counter()
            B2 = assemble_bem(mesh, cache_path=cp)
            dt_cache = time.perf_counter() - t1
            assert np.array_equal(B1, B2), "Cached BEM matrix not bit-identical!"
            print(f"  cache round-trip bit-identical, load time={dt_cache*1e3:.2f} ms")


def test_bem_meshes():
    _check_bem_mesh("cube60_n6", make_cube_mesh(60e-9, 6), test_cache=True)
    if TO100_PAT.exists():
        _check_bem_mesh("to_100nm.pat", read_pat(TO100_PAT))
    if V120_PAT.exists():
        _check_bem_mesh("V120_mesh.pat", read_pat(V120_PAT))


if __name__ == "__main__":
    test_lindholm_vs_gauss_both_sides()
    test_bem_meshes()
    print("\nALL BEM TESTS PASSED!")
