"""Mixed precision with a double-precision reference state (matrix-free solver)."""
from __future__ import annotations

import csv
import tempfile

import numpy as np
import torch
from ferrofem import FerroFEM, magnetite, make_cube_mesh, merge_meshes, normalize
from ferrofem.forc import CheckedSweep
from ferrofem.gpu import MatrixFreeHybridGPUSolver, PureGPUBatchedSolver

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOL = 1e-4


def build():
    rng = np.random.default_rng(5)
    grain = make_cube_mesh(60e-9, 4)
    shifts = [(80e-9 * i, 80e-9 * j, 80e-9 * k) for i in range(3) for j in range(2) for k in range(2)]
    mesh = merge_meshes([grain] * len(shifts), shifts=shifts)
    material = magnetite(20.0)
    axes = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in shifts]
    axes = [r * np.sign(np.linalg.det(r)) for r in axes]
    model = FerroFEM(mesh, material, demag_backend="hybrid",
                     materials_by_subdomain={i + 1: dict(material, crystal_axes=r) for i, r in enumerate(axes)})
    field = np.array([[0.18, 0.02, 0.01], [-0.02, 0.17, 0.03], [0.1, 0.1, 0.1], [0.01, -0.03, 0.15]])
    m = np.stack([normalize(b + 0.02 * rng.normal(size=(mesh.n_nodes, 3))) for b in field], axis=2)
    to = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=DEVICE)
    return model, [to(m[:, i]) for i in range(3)], to(field.T)


def rms(v):
    return sum(x * x for x in v).mean(0).sqrt().max().item()


def main():
    model, m, b = build()
    double = MatrixFreeHybridGPUSolver(model, DEVICE, precision="fp64")
    mixed = MatrixFreeHybridGPUSolver(model, DEVICE, precision="mixed")

    *exact, demag = double.eg_batch(*m, b, return_demag=True)
    for x, y in zip(exact, double.eg_batch(*m, b)):
        torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-9)
    same = mixed.eg_batch(*m, b, reference=demag)
    for x, y in zip(exact, same):
        torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-9)

    near = [x + 1e-3 * d for x, d in zip(m, (0.3, -0.2, 0.1))]
    length = sum(x * x for x in near).sqrt()
    near = [x / length for x in near]
    target = double.eg_batch(*near, b)[1:]
    plain = rms([x - y for x, y in zip(mixed.eg_batch(*near, b)[1:], target)])
    referenced = rms([x - y for x, y in zip(mixed.eg_batch(*near, b, reference=demag)[1:], target)])
    print(f"Gradient error: single precision {plain:.1e}, with reference {referenced:.1e} k_BT")
    assert referenced < 0.05 * plain

    options = dict(tol=TOL, maxit=800, tol_mode="rms", max_alpha=2.0)
    states, stats, iterations = {}, {}, {}
    with tempfile.TemporaryDirectory() as folder:
        for name, primary, refresh in (("double", double, 50), ("reference", mixed, 50), ("single pass", mixed, None)):
            sweep = CheckedSweep(primary, double, folder, refresh=refresh)
            *state, total = sweep(*m, b, context=name, **options)
            assert sweep.residual(state, b).max().item() < TOL
            states[name], stats[name] = torch.stack(state), sweep.stats()
            with sweep.log.open() as f:
                rows = list(csv.DictReader(f))
            iterations[name] = [int(r["iterations"]) for r in rows]
            assert total == sum(int(r["iterations"]) + int(r["extra_iterations"]) for r in rows)
        assert stats["double"]["refresh"] is None and stats["reference"]["refresh"] == 50
        assert stats["reference"]["retried"] == 0
        difference = (states["reference"] - states["double"]).abs().max().item()
        print("Iterations:", iterations, f"largest difference to double {difference:.1e}")
        assert difference < 1e-3
        assert max(iterations["reference"]) < 1.5 * max(iterations["double"]) + 50

        again = CheckedSweep(mixed, double, folder)
        *_, total = again(*states["reference"], b, context="converged", **options)
        assert total == 0
        short = CheckedSweep(mixed, double, folder)
        *state, _ = short(*m, b, context="short budget", **dict(options, maxit=7))
        assert short.stats()["retried"] == 4 and short.residual(state, b).max().item() < TOL
        dense = PureGPUBatchedSolver(model, DEVICE, precision="mixed")
        assert CheckedSweep(dense, double, folder).refresh is None
        with np.testing.assert_raises(ValueError):
            CheckedSweep(mixed, double, folder, refresh=0)
    print("REFERENCE STATE TESTS PASSED")


if __name__ == "__main__":
    main()
