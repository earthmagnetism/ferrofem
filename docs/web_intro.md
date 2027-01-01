`ferrofem` computes the magnetisation inside magnetic grains of any shape, for one grain or for a group of grains that act on each other. It relaxes many states at the same time on a GPU or a CPU, which suits hysteresis loops and first-order reversal curve (FORC) diagrams.

![Three calculations with ferrofem. (a) Vortex state in a 100 nm magnetite sphere, seen in the central plane; arrows show the in-plane magnetisation and colour the out-of-plane part. (b) Descending branch of the same sphere for four field directions, relaxed as one batch. (c) FORC diagram of 30 interacting magnetite platelets, averaged over four field directions, computed from the measurements supplied with the source code (smoothing factor 6).](overview.svg)

## Interactive examples

[![Thirty interacting magnetite platelets at −20 mT on the descending branch. Red and blue show the magnetisation along and against the field axis.](clusters/preview.png)](clusters.html)

- [Interacting platelets](clusters.html): 30 magnetite platelets, 26,040 nodes, followed from +250 to −250 mT. Any platelet can be selected to see its vortex.
- [Vortex in a sphere](vortex.html): a 120 nm magnetite sphere, which can be turned and cut. The page was written by `export_html` and loads the three.js library from unpkg.com.

## Installation

```
git clone https://github.com/earthmagnetism/ferrofem.git
cd ferrofem
python -m pip install .                  # NumPy and SciPy
python -m pip install ".[gpu,plot,dev]"  # adds PyTorch, Matplotlib and pytest
```

Python 3.9 or later. PyTorch is needed for batched relaxation, on a CPU as well as on a GPU. For CUDA, install a matching PyTorch build first. To check the installation:

```
python examples/quickstart_cpu.py
python tests/run_all.py --standalone --installed
```

## How it works

1. **Mesh.** Each grain is divided into tetrahedra. The magnetisation is a unit vector at every node and varies linearly in between.
2. **Energy.** Exchange, anisotropy and field energy come from the finite elements. The stray field is solved with finite elements inside the grain and boundary elements on its surface, so the space around the grain needs no mesh.
3. **Batch.** Many states, each with its own applied field, are relaxed together. A state leaves the batch when it has converged.
4. **Acceptance.** Every relaxed state is checked in double precision before the field moves on. A state that fails is relaxed further. If it still fails, the calculation stops and saves it.
5. **Groups of grains.** Near grains are coupled by exact boundary-element blocks, distant grains by dipole and quadrupole moments.

Units are SI: metres, tesla and J/m³. Relaxation reports energies and gradients in k~B~T.

## Tutorials

The numbers in the comments come from a two-core Linux CPU. The last digits can differ on other machines.

### One grain

Relax a vortex in a 100 nm magnetite sphere and list its energy terms. This takes about 20 seconds and needs only NumPy and SciPy.

```python
import numpy as np
import ferrofem as ff

mesh = ff.make_sphere_mesh(100e-9, n_sub=3, n_rad=4)      # 2,569 nodes
model = ff.FerroFEM(mesh, ff.magnetite(20.0))             # material constants at 20 °C

# start from a vortex around z, then descend to a nearby energy minimum
x, y, z = mesh.coords.T
r = np.hypot(x, y) + 1e-12
core = np.exp(-(r / 20e-9)**2)
m0 = ff.normalize(np.column_stack([-y / r * (1 - core), x / r * (1 - core), core + 1e-3]))
m, energy, residual, iterations = model.relax(m0, tol=1e-4)

print(f"{energy:.1f} kT")                                 # 4049.4 kT
terms = model.energy_components(m)
print(f"{terms['exchange'] / model.kT:.1f}")              # 3024.9
print(f"{terms['demag'] / model.kT:.1f}")                 # 1380.0
print(f"{terms['anisotropy'] / model.kT:.1f}")            # -355.5

ff.export_html(mesh, m, "vortex.html")                    # interactive 3D page
ff.export_vtu(mesh, m, "vortex.vtu")                      # file for ParaView
```

### Many fields at once

`examples/quickstart_cpu.py` follows a 100 nm sphere from +200 to −200 mT along four field directions. The four histories are the four columns of one batch.

```
python examples/quickstart_cpu.py
accepted 164/164 states (CheckedSweep stops on any unresolved state); continued: 1; log quickstart_out/residuals_….csv
```

It takes less than a minute and writes the four branches to `quickstart_out/branch.csv` and one line per state to the residual log. Add `--device cuda` to run it on a GPU. The 325-node mesh keeps the example short and is too coarse for a study; Section 1 gives the mesh size to use. Sections 3 and 4 explain the solver and the acceptance check.

### Two interacting grains

Two 40 nm spheres with a 5 nm gap show what the coupling does. The script needs PyTorch and takes about 20 seconds.

```python
import numpy as np
import torch
import ferrofem as ff
from ferrofem.forc import CheckedSweep

grain, mat = ff.make_sphere_mesh(40e-9, n_sub=2, n_rad=2), ff.magnetite(20.0)
axis = np.array([0.05, 0.03, 1.0])                        # field close to z
axis /= np.linalg.norm(axis)

def remanence(positions):
    """Relax from +200 mT to zero field and return M/Ms along the field axis."""
    n = len(positions)
    mesh = ff.merge_meshes([grain] * n, positions)
    model = ff.make_model(mesh, mat, device="cpu", materials_by_subdomain={i + 1: mat for i in range(n)})
    solver = ff.PureGPUBatchedSolver(model, device="cpu", precision="fp64")
    sweep = CheckedSweep(solver, solver, "logs")
    m = [torch.full((mesh.n_nodes, 1), float(a), dtype=torch.float64) for a in axis]
    for b_mT in range(200, -1, -10):
        field = torch.tensor(1e-3 * b_mT * axis[:, None])
        *m, _ = sweep(*m, field, context=f"{b_mT} mT", tol=1e-4, maxit=4000, tol_mode="rms")
    along = sum(a * c[:, 0].numpy() for a, c in zip(axis, m))
    return mesh.node_vols @ along / mesh.total_volume

print(f"{remanence([(0, 0, 0)]):.2f}")                    # 0.62  one grain
print(f"{remanence([(0, 0, 0), (45e-9, 0, 0)]):.2f}")     # 0.04  side by side
print(f"{remanence([(0, 0, 0), (0, 0, 45e-9)]):.2f}")     # 0.73  in line with the field
```

Grains in line with the field support each other and raise the remanence. Side by side they turn against each other and nearly cancel it.

### A FORC diagram

The source code includes the reversal curves of 30 interacting platelets. Turning them into a FORC density needs only NumPy and SciPy. Run this from the repository root.

```python
import numpy as np
from ferrofem.forc import bracketed_grid, forc_distribution, to_coercivity_interaction

run = "benchmarks/mumag/forc_v3_colab/FORC_v3/9c331f44a581/coupled/checked_68e57889c1486126d7db/"
data = np.load(run + "forc_cluster30_t4_o4.npz")
B = data["B_grid_mT"]
M = bracketed_grid(data["B_irreg_mT"], data["M_grid_irreg"], B)   # regular 2 mT grid
rho = forc_distribution(B, M, sf=6)

i, j = np.unravel_index(np.nanargmax(rho), rho.shape)
print(to_coercivity_interaction(B, i, j))                 # (37.0, -23.0): peak at Bc, Bu in mT
```

To compute new curves, use the two drivers `benchmarks/colab_plate_cluster.py` and `benchmarks/colab_plate_cluster_nonint_control.py`. The runs of the paper used a Tesla T4 or an A100.

The numbered sections that follow are the user manual. "The paper" is the article cited at the end of this page.
