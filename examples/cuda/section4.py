import numpy as np, torch
from ferrofem import make_sphere_mesh, magnetite, make_model
from ferrofem.gpu import PureGPUBatchedSolver
from ferrofem.forc import CheckedSweep

mesh = make_sphere_mesh(100e-9, n_sub=3, n_rad=4)              # 2,569 nodes
model = make_model(mesh, magnetite(20.0), device="cuda")
solver = PureGPUBatchedSolver(model, device="cuda", precision="mixed")
verifier = PureGPUBatchedSolver(model, device="cuda", precision="fp64")
sweep = CheckedSweep(solver, verifier, "sweep_logs")           # double-precision acceptance

dirs = np.array([[0, 0, 1], [1, 1, 0], [1, 1, 1], [1, 2, 0], [2, 1, 1], [1, 2, 3]], float)
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)           # one column per field direction
rng = np.random.default_rng(0)
m0 = dirs[None, :, :] + 0.05 * rng.normal(size=(mesh.n_nodes, len(dirs), 3))
m0 /= np.linalg.norm(m0, axis=-1, keepdims=True)              # unit vector at every node
Mx, My, Mz = (torch.as_tensor(m0[..., i].copy(), device="cuda") for i in range(3))

for b_mT in np.arange(200.0, -201.0, -10.0):                   # descending branch
    B = torch.as_tensor(1e-3 * b_mT * dirs.T.copy(), device="cuda")   # (3, K) in tesla
    Mx, My, Mz, _ = sweep(Mx, My, Mz, B, context=f"{b_mT:+.0f} mT",
                          tol=1e-3, maxit=4000, tol_mode="rms")
print(sweep.stats())    # states checked and continued; per-state residuals in sweep_logs/
import csv
with sweep.log.open() as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 246 and sweep.stats()['states'] == 246
assert all(int(r['accepted']) == 1 and float(r['final_rms']) < 1e-3 for r in rows)
print("Max final RMS", max(float(r['final_rms']) for r in rows))
