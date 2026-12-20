"""Tests for ferrofem.multigrain (non-interacting batched solver) and ferrofem.forc."""
import tempfile

import numpy as np

from ferrofem import FerroFEM, magnetite, normalize
from ferrofem.forc import bracketed_grid, forc_distribution, to_coercivity_interaction
from ferrofem.mesh import make_cube_mesh


def test_forc_distribution_recovers_mixed_derivative():
    x = np.linspace(-50.0, 50.0, 41)
    br, b = np.meshgrid(x, x, indexing="ij")
    a = 3e-4
    m = 0.2 + 1e-3 * b + a * br * b - 2e-5 * b * b
    m[br > b] = np.nan  # only B >= Br is measured
    rho = forc_distribution(x, m, 3)
    ok = np.isfinite(rho)
    assert ok.sum() > 600
    np.testing.assert_allclose(rho[ok], -a / 2, rtol=0, atol=1e-12)
    assert to_coercivity_interaction(x, 10, 30) == ((x[30] - x[10]) / 2, (x[30] + x[10]) / 2)


def test_bracketed_grid_does_not_extrapolate():
    h = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    raw = np.full((5, 5), np.nan)
    for i in (0, 2):  # two reversal curves, measured for B >= Br
        raw[i, i:] = np.linspace(-1, 1, 5)[i:]
    x = np.linspace(-20.0, 20.0, 9)
    g = bracketed_grid(h, raw, x)
    assert np.isnan(g[x > 0][:, 0]).all()  # Br above the last reversal field: no data, no extrapolation
    assert np.isfinite(g[0, -1]) and np.isfinite(g[4, -1])
    np.testing.assert_allclose(g[0, -1], 1.0)


def test_descending_branch_is_interpolated_independently():
    h = np.array([-7., -3., 1., 6.])
    x = np.arange(-9., 9.)
    # Return values are deliberately different from the descending branch.
    raw = np.array([[-.8, .5, .6, .7], [np.nan, -.2, .4, .8],
                    [np.nan, np.nan, .6, .9], [np.nan] * 4])
    original = raw.copy()
    g = bracketed_grid(h, raw, x)
    expected = np.interp(x, h[:3], [-.8, -.2, .6], left=np.nan, right=np.nan)
    np.testing.assert_allclose(g.diagonal(), expected)
    np.testing.assert_allclose(g.diagonal()[x == 0], .4)
    assert np.isnan(g[np.tril_indices(x.size, -1)]).all()
    assert np.isnan(g[:, x > 6]).all()
    assert np.isnan(g[x < -7]).all()
    np.testing.assert_array_equal(raw, original)


def test_sparse_diagonal_and_invalid_axes():
    h = np.array([-4., 0., 4.])
    a = np.full((3, 3), np.nan)
    a[1, 1] = .25
    a[2, 0] = 10.  # Outside the acquisition triangle.
    g = bracketed_grid(h, a, np.arange(-5., 6.))
    assert np.isfinite(g).sum() == 1 and g[5, 5] == .25
    assert np.isnan(bracketed_grid(h, a, [-1., 1.])).all()
    for bad in ([0., 0.], [0., np.nan], [1., -1.], [[0., 1.]], []):
        with np.testing.assert_raises(ValueError):
            bracketed_grid(h, a, bad)
    with np.testing.assert_raises(ValueError):
        bracketed_grid(h, a[:2], h)


def _two_plate_setup():
    from ferrofem.multigrain import BlockDiagonalNonIntGPUSolver
    import torch
    torch.set_num_threads(1)
    mesh = make_cube_mesh(20e-9, 2)
    rng = np.random.default_rng(7)
    rots = []
    for _ in range(2):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rots.append(q * np.sign(np.linalg.det(q)))
    mat = dict(magnetite(20.0))
    mat["K2"] = -5e3  # make sure K2 is exercised
    solver = BlockDiagonalNonIntGPUSolver([mesh, mesh], rots, torch.device("cpu"), precision="fp64", material=mat)
    return solver, mesh, rots, mat


def test_block_diagonal_matches_isolated_models():
    import torch
    solver, mesh, rots, mat = _two_plate_setup()
    assert solver.K2 == mat["K2"]
    rng = np.random.default_rng(3)
    ms = [normalize(rng.normal(size=(mesh.n_nodes, 3))) for _ in range(2)]
    M = [torch.as_tensor(np.stack([m[:, k] for m in ms])[:, :, None]) for k in range(3)]
    b = np.array([0.01, -0.02, 0.005])
    E, *G = solver.eg_batch(*M, torch.as_tensor(b[:, None]))
    for p in range(2):
        model = FerroFEM(mesh, dict(mat, crystal_R=rots[p]))
        model.set_field(b)
        e_ref, g_ref = model.eg(ms[p], in_kT=True)
        g = np.column_stack([G[k][p, :, 0].numpy() for k in range(3)])
        assert abs(E[p, 0].item() - e_ref) <= 1e-10 * max(abs(e_ref), 1.0)
        assert np.linalg.norm(g - g_ref) <= 1e-10 * max(np.linalg.norm(g_ref), 1.0)


def test_control_rechecks_parity():
    """The control must still detect a known energy error after a successful check."""
    import sys
    from pathlib import Path
    from unittest.mock import patch
    import torch
    from ferrofem.forc import CheckedSweep
    from ferrofem.multigrain import BlockDiagonalNonIntGPUSolver

    root = Path(__file__).resolve().parents[1]
    with patch.object(sys, "path", [str(root), *sys.path]):
        from benchmarks import colab_plate_cluster_nonint_control as control
        from benchmarks import forc_guard

    assert control.BlockDiagonalNonIntGPUSolver is BlockDiagonalNonIntGPUSolver
    assert forc_guard.CheckedSweep is CheckedSweep
    mesh = make_cube_mesh(12e-9, 2)
    solver = control.BlockDiagonalNonIntGPUSolver(
        [mesh, mesh], [np.eye(3), np.eye(3)], torch.device("cpu"), precision="fp64"
    )
    assert solver.verify_parity()["max_rel_dE"] < 1e-10
    evaluate = solver.eg_batch

    def shifted_energy(*args):
        energy, *gradient = evaluate(*args)
        return (energy + energy.abs().clamp_min(1.0), *gradient)

    with patch.object(solver, "eg_batch", shifted_energy):
        assert solver.verify_parity()["max_rel_dE"] > 0.9
    assert solver.verify_parity()["max_rel_dE"] < 1e-10


def test_checked_sweep_accepts_and_logs():
    import torch
    from ferrofem.forc import CheckedSweep
    solver, mesh, rots, mat = _two_plate_setup()
    rng = np.random.default_rng(5)
    m0 = normalize(rng.normal(size=(2 * mesh.n_nodes * 2, 3))).reshape(2, mesh.n_nodes, 2, 3)
    x, y, z = (torch.as_tensor(m0[..., k].copy()) for k in range(3))
    b = torch.zeros((3, 2), dtype=torch.float64)
    with tempfile.TemporaryDirectory() as d:
        sweep = CheckedSweep(solver, solver, d, retry=4000)
        *m, total = sweep(x, y, z, b, context="test", tol=1e-4, maxit=4000)
        assert sweep.log.exists() and total > 0
        assert float(sweep.residual(m, b).max()) < 1e-4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
