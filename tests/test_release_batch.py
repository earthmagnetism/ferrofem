"""Compare both batched solvers with separate CPU evaluations and exercise failure paths."""
import csv
from pathlib import Path
import runpy
import tempfile
import numpy as np
import torch

import ferrofem as ff
from ferrofem.forc import CheckedSweep, fingerprint
from ferrofem.multigrain import BlockDiagonalNonIntGPUSolver

DEVICE = torch.device("cuda" if ff.has_cuda() else "cpu")
torch.set_num_threads(1)


def _columns(mesh):
    rng = np.random.default_rng(907)
    m = np.stack([ff.normalize(rng.standard_normal((mesh.n_nodes, 3))) for _ in range(3)], axis=2)
    b = rng.uniform(-.05, .05, size=(3, 3))
    tensors = [torch.tensor(a, device=DEVICE) for a in (*m.transpose(1, 0, 2), b)]
    return m, b, tensors


def test_batch_components():
    grain = ff.make_cube_mesh(18e-9, 2)
    mesh = ff.merge_meshes([grain]*3, shifts=[(0,0,0), (30e-9,0,0), (150e-9,0,0)])
    m, b, tensors = _columns(mesh)
    stress = ff.uniaxial_stress_tensor(mesh.n_nodes, 2e7, (1., 2., 1.), 3e-5)
    for bulk, inter, st in [(0.,0.,None), (3e-4,0.,None), (0.,2e-4,None), (0.,0.,stress), (3e-4,2e-4,stress)]:
        mat = dict(ff.magnetite(20.), D_bulk=bulk, D_int=inter, euler_deg=(15., 25., 40.))
        model = ff.FerroFEM(mesh, mat, stress_tensor=st, demag_backend="hybrid")
        refs = []
        for k in range(3):
            model.set_field(b[:, k])
            refs.append(model.eg(m[:, :, k], in_kT=True))
        model.set_field(None)
        for cls in (ff.PureGPUBatchedSolver, ff.MatrixFreeHybridGPUSolver):
            for precision, limit in (("fp64", 1e-10), ("mixed", 1e-5)):
                solver = cls(model, device=DEVICE, precision=precision)
                e, *g = solver.eg_batch(*tensors)
                assert e.device.type == DEVICE.type
                grads = torch.stack(g, dim=1).cpu().numpy()
                for k, (e0, g0) in enumerate(refs):
                    assert abs(e[k].item() - e0) < limit * abs(e0)
                    assert np.linalg.norm(grads[:, :, k] - g0) < limit * np.linalg.norm(g0)
                if bulk == inter == 0 and st is None:
                    *out, _ = solver.relax_batch(*tensors, maxit=5, tol=1e-5, tol_mode="rms")
                    final = solver.eg_batch(*out, tensors[-1])[0]
                    assert torch.all(final < e)
                    torch.testing.assert_close(sum(x*x for x in out), torch.ones_like(out[0]), rtol=1e-12, atol=1e-12)
    print(f"{DEVICE}: 2 solvers x 2 precisions x 5 term combinations x 3 columns")


def test_block_control_and_device_policy():
    assert ff.auto_greens_max_n(123) == 123 and ff.auto_greens_max_n() > 0
    assert ff.recommended_gpu_precision(DEVICE) in ("fp64", "mixed")
    if DEVICE.type == "cpu":
        assert ff.recommended_gpu_precision() == "fp64" and ff.auto_greens_max_n() == 6000
    mesh = ff.make_cube_mesh(12e-9, 2)
    rots = [np.eye(3), ff.euler_to_rotation(13, 22, 30)]
    for precision, limit in (("fp64", 1e-10), ("mixed", 1e-5)):
        solver = BlockDiagonalNonIntGPUSolver([mesh]*2, rots, DEVICE, precision)
        for _ in range(2):
            p = solver.verify_parity()
            assert max(p["max_rel_dE"], p["max_rel_dG"]) < limit
    with np.testing.assert_raises(ValueError):
        BlockDiagonalNonIntGPUSolver([mesh]*2, rots, DEVICE, material=dict(ff.magnetite(20.), D_bulk=1e-4))


def test_retry_log_and_failure_snapshot():
    mesh = ff.make_cube_mesh(12e-9, 2)
    model = ff.FerroFEM(mesh, ff.magnetite(20.))
    _, _, args = _columns(mesh)
    primary = ff.PureGPUBatchedSolver(model, DEVICE, precision="mixed")
    verifier = ff.PureGPUBatchedSolver(model, DEVICE, precision="fp64")
    with tempfile.TemporaryDirectory() as folder:
        with np.testing.assert_raises(ValueError):
            CheckedSweep(primary, primary, folder)
        sweep = CheckedSweep(primary, verifier, folder, retry=1)
        with np.testing.assert_raises(RuntimeError):
            sweep(*args, ids=[7,8,9], context="exhaust", tol=1e-15, maxit=1, tol_mode="rms")
        stats = sweep.stats()
        assert stats["retried"] == stats["states"] == 3 and stats["calls"] == 1
        with sweep.log.open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 3 and all(r["accepted"] == "0" and int(r["extra_iterations"]) > 0 for r in rows)
        with np.load(next(Path(folder).glob("unresolved_*.npz"))) as data:
            np.testing.assert_array_equal(data["ids"], [7,8,9])
            np.testing.assert_array_equal(data["field_T"], args[-1].cpu().numpy().T)
            assert np.isfinite(data["states"]).all() and data["states"].shape == (mesh.n_nodes,3,3)
        retry = CheckedSweep(primary, verifier, folder, retry=4000)
        *m, _ = retry(*args, context="retry", tol=1e-4, maxit=1, tol_mode="rms")
        assert retry.stats()["retried"] == 3
        assert retry.residual(m, args[-1]).max().item() < 1e-4


def test_field_grid_and_run_identity():
    sampling = Path(__file__).resolve().parents[1] / "benchmarks/forc_sampling.py"
    build = runpy.run_path(str(sampling))["build_adaptive_field_grid"]
    b = np.linspace(-150, 180, 331)
    grid = build(b[::-1], np.tanh((b[::-1]+15)/7), b, np.tanh((b-15)/7))
    assert grid.size == 60 and grid[0] == -150 and grid[-1] == 180
    steps = np.diff(grid)
    assert steps.min() >= 2-1e-8 and steps.max() <= 12+1e-8
    assert np.mean(steps[abs(grid[:-1]) < 25]) < np.mean(steps[grid[:-1] > 100])
    assert fingerprint({"a": 1, "b": 2}, grid) == fingerprint({"b": 2, "a": 1}, grid.copy())
    assert fingerprint({}, grid) != fingerprint({}, grid[::-1])


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("PASS", name)
