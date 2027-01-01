# ferrofem: notes for AI agents

`ferrofem` is a Python/PyTorch package for finite-element/boundary-element micromagnetics of magnetic grains, singly or in interacting groups. It relaxes many states in one batch on a CUDA GPU or a CPU. Typical tasks are hysteresis loops, first-order reversal curves (FORCs), vortex states, LLG dynamics and energy barriers.

- User manual: `docs/USER_MANUAL.md` (web version: https://earthmagnetism.github.io/ferrofem/)
- Tutorials: `docs/web_intro.md`
- Reference results: `docs/VALIDATION.md`
- `help(ferrofem.<name>)` shows the arguments of each function.

## Install and check

```bash
python -m pip install .                    # NumPy and SciPy: single states, LLG, FORC processing
python -m pip install ".[gpu,plot,dev]"    # adds PyTorch, needed for batches on CPU and GPU
python examples/quickstart_cpu.py          # about a minute; ends with "accepted 164/164 states"
python tests/run_all.py --standalone --installed
```

For CUDA, install a matching PyTorch build first.

## A complete field sweep

```python
import numpy as np, torch
import ferrofem as ff
from ferrofem.forc import CheckedSweep

mesh = ff.make_sphere_mesh(60e-9, n_sub=2, n_rad=2)            # diameter in metres
model = ff.make_model(mesh, ff.magnetite(20.0), device="cpu")  # temperature in °C
solver = ff.PureGPUBatchedSolver(model, device="cpu", precision="fp64")
sweep = CheckedSweep(solver, solver, "logs")                   # double-precision test of every state

axes = np.array([[0.02, 0.01, 1.0], [1.0, 1.02, 0.01]]).T      # one field direction per column, shape (3, K)
axes /= np.linalg.norm(axes, axis=0)
m = [torch.tensor(np.tile(a, (mesh.n_nodes, 1))) for a in axes]  # three tensors of shape (N, K)

for b in np.linspace(0.2, -0.2, 21):                           # tesla
    *m, _ = sweep(*m, torch.tensor(b * axes), context=f"{b:.3f} T", tol=1e-4, maxit=4000, tol_mode="rms")
    M = sum(a[None] * c.numpy() for a, c in zip(axes, m))      # projection on the field, (N, K)
    print(f"{b:+.3f}", mesh.node_vols @ M / mesh.total_volume)  # M/Ms of each column
```

On a GPU use `device="cuda"`. Add `precision="mixed"` for the first solver only and keep an `fp64` solver as the second argument of `CheckedSweep`.

## Conventions

- SI units: metres, tesla, J/m³. Material presets take °C; `T_K` arguments take kelvin. Relaxation reports energies and gradients in k_BT.
- Magnetisation is a unit vector per node: `(N, 3)` for one state, three `(N, K)` tensors for a batch of K states. The applied field of a batch is `(3, K)`.
- Subdomain labels start at 1. For several grains use `merge_meshes` and `materials_by_subdomain={1: ..., 2: ...}`.

## Points to check in a calculation

- **Mesh.** Keep element edges at or below the exchange length √(2A/(μ₀M_s²)), 9.6 nm for magnetite at 20 °C, where a vortex core or wall matters. Repeat on a finer mesh before reporting a value. The meshes in the examples are coarse.
- **History.** A relaxed state is a local minimum that depends on the starting state and the field history. Follow a branch from saturation in small steps. Do not relax each field from an independent start unless that is the question.
- **Symmetry.** A field exactly along a symmetry axis can hold a state on a saddle. Tilt the field slightly.
- **Convergence.** Use `CheckedSweep` for field histories. If it raises `RuntimeError`, a state did not reach the tolerance: increase `retry` or `maxit`, and do not skip the state.
- **Memory.** `PureGPUBatchedSolver` stores N² matrix entries for all N nodes. Use `MatrixFreeHybridGPUSolver` for large assemblies.
- **Barriers.** Use a `gneb` result only if `converged` is true, and check that the saddle has one negative mode.
- **Report** the mesh, material constants, tolerance, precision, device and ferrofem version with the results.

## Working on the code

- `docs/index.html` is generated. Edit `docs/web_intro.md`, `docs/USER_MANUAL.md` or `docs/web_end.md`, then run `docs/build.sh` (needs pandoc 3).
- Run `python tests/run_all.py --standalone` after a change. The examples in Sections 8–11 of the manual are run as tests.
- The three `.patch` files in `merrill_patches/` are under the GNU AGPL v3. Everything else is under the MIT licence.

## Citation

The reference for work that uses ferrofem 0.1.0 (also in `CITATION.cff`):

> Zhao, X., and Chou, Y.-M. (2026). *ferrofem: batched GPU finite-element/boundary-element micromagnetics for isolated and interacting grains* (version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25835756
