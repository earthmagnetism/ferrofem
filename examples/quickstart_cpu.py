"""Quick start: a descending field branch for several field directions at once, with per-state
double-precision acceptance. Runs on a CPU in about a minute; pass --device cuda to use a GPU.

    python examples/quickstart_cpu.py [--device cpu|cuda] [--out quickstart_out]

Expected output (CPU): every state accepted ("accepted 164/164"), a residual log
residuals_<session>.csv and branch.csv in the output folder.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import torch
from ferrofem import make_sphere_mesh, magnetite, make_model, PureGPUBatchedSolver
from ferrofem.forc import CheckedSweep

p = argparse.ArgumentParser()
p.add_argument("--device", default="cpu")
p.add_argument("--out", default="quickstart_out")
a = p.parse_args()
torch.manual_seed(0)

mesh = make_sphere_mesh(100e-9, n_sub=2, n_rad=2)                 # 325 nodes, 100 nm sphere
model = make_model(mesh, magnetite(20.0), device=a.device)
solver = PureGPUBatchedSolver(model, device=a.device, precision="fp64")
sweep = CheckedSweep(solver, solver, a.out)                       # double-precision acceptance and residual log

dirs = np.array([[0, 0, 1], [1, 1, 0], [1, 1, 1], [1, 2, 3]], float)
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)               # one column per field direction
rng = np.random.default_rng(0)
m0 = dirs[None, :, :] + 0.05 * rng.normal(size=(mesh.n_nodes, len(dirs), 3))
m0 /= np.linalg.norm(m0, axis=-1, keepdims=True)                  # unit vector at every node
dt = torch.float64
Mx, My, Mz = (torch.as_tensor(m0[..., i].copy(), device=a.device, dtype=dt) for i in range(3))
V = torch.as_tensor(mesh.node_vols, device=a.device, dtype=dt)          # lumped nodal volumes

rows = []
for b_mT in np.arange(200.0, -201.0, -10.0):                       # descending branch, 41 fields
    B = torch.as_tensor(1e-3 * b_mT * dirs.T.copy(), device=a.device, dtype=dt)  # (3, K), tesla
    Mx, My, Mz, _ = sweep(Mx, My, Mz, B, context=f"{b_mT:+.0f} mT", tol=1e-4, maxit=4000, tol_mode="rms")
    # magnetisation along each field direction, volume-weighted
    m_par = [float(((Mx[:, k] * dirs[k, 0] + My[:, k] * dirs[k, 1] + Mz[:, k] * dirs[k, 2]) * V).sum() / V.sum())
             for k in range(len(dirs))]
    rows.append([b_mT, *m_par])

out = Path(a.out)
with (out / "branch.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["B_mT", "M_001", "M_110", "M_111", "M_123"]); w.writerows(rows)
s = sweep.stats()
print(f"accepted {s['states']}/{s['states']} states (CheckedSweep stops on any unresolved state); "
      f"continued: {s['retried']}; log {out / s['log']}")
