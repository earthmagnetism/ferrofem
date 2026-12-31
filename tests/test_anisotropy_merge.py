"""Check the merged anisotropy terms of the batched solvers against the reference CPU model."""
from __future__ import annotations

import numpy as np
import torch
from ferrofem import FerroFEM, iron, magnetite, make_cube_mesh, merge_meshes, normalize
from ferrofem.gpu import MatrixFreeHybridGPUSolver, PureGPUBatchedSolver


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def compare(model, solver, rng, n_terms):
    assert len(solver.anis_blocks) == n_terms, len(solver.anis_blocks)
    m = np.stack([normalize(rng.normal(size=(model.mesh.n_nodes, 3))) for _ in range(3)], axis=2)
    fields = np.array([[0.0, 0.0, 0.0], [0.03, -0.01, 0.02], [0.0, 0.05, 0.0]])
    device = solver.anis_blocks[0]["V"].device
    parts = [torch.as_tensor(m[:, i].copy(), device=device) for i in range(3)]
    out = solver.eg_batch(*parts, torch.as_tensor(fields.T.copy(), device=device))
    energy, *grad = [x.cpu().numpy() for x in out]
    worst = 0.0
    for k in range(3):
        model.set_field(fields[k])
        e, g = model.eg(m[:, :, k], in_kT=True)
        gk = np.stack([x[:, k] for x in grad], axis=1)
        worst = max(worst, abs(e - energy[k]) / abs(e), np.linalg.norm(g - gk) / np.linalg.norm(g))
    print(f"{n_terms} term(s): largest relative difference {worst:.1e}")
    assert worst < 1e-10


def test_separate_grains():
    """Separate grains need one term per set of constants, whatever their crystal axes."""
    rng = np.random.default_rng(3)
    grain = make_cube_mesh(20e-9, 2)
    mesh = merge_meshes([grain] * 5, shifts=[(30e-9 * i, 0.0, 0.0) for i in range(5)])
    fe, mt = iron(20.0), magnetite(20.0)
    axes = [rotation(rng) for _ in range(5)]
    cases = {
        "own axes": ([dict(mt, crystal_axes=r) for r in axes], 1),
        "common axes": ([dict(mt, crystal_axes=axes[0])] * 5, 1),
        "no rotation": ([mt] * 5, 1),
        "rotated and not rotated": ([mt if i % 2 else dict(mt, crystal_axes=axes[i]) for i in range(5)], 1),
        "two materials": ([dict(fe if i % 2 else mt, crystal_axes=axes[i]) for i in range(5)], 2),
    }
    for name, (materials, n_terms) in cases.items():
        print(name)
        model = FerroFEM(mesh, mt, materials_by_subdomain={i + 1: d for i, d in enumerate(materials)}, demag_backend="hybrid")
        compare(model, MatrixFreeHybridGPUSolver(model, "cpu", precision="fp64"), rng, n_terms)
    model = FerroFEM(mesh, mt, materials_by_subdomain={i + 1: d for i, d in enumerate(cases["own axes"][0])}, demag_backend="dense")
    compare(model, PureGPUBatchedSolver(model, "cpu", precision="fp64"), rng, 1)


def test_grains_in_contact():
    """Grains that share interface nodes keep separate terms."""
    rng = np.random.default_rng(4)
    mesh = make_cube_mesh(40e-9, 4)
    x = mesh.coords[mesh.tets].mean(axis=1)[:, 0]
    mesh.subdomains = np.where(x < 20e-9, 1, 2).astype(np.int64)
    mt = magnetite(20.0)
    model = FerroFEM(mesh, mt, materials_by_subdomain={i: dict(mt, crystal_axes=rotation(rng)) for i in (1, 2)}, demag_backend="dense")
    compare(model, PureGPUBatchedSolver(model, "cpu", precision="fp64"), rng, 2)


if __name__ == "__main__":
    test_separate_grains()
    test_grains_in_contact()
