# ferrofem

`ferrofem` is an open-source Python/PyTorch package for finite-element/boundary-element micromagnetics of
magnetic grains of arbitrary shape, singly or in magnetostatically interacting groups. It is designed for
calculations that need many energy minimisations along prescribed field histories, such as hysteresis loops and
first-order reversal curve (FORC) diagrams of grain assemblies, and runs them in batches on a GPU or on a CPU.

The package accompanies the paper *ferrofem: batched GPU finite-element/boundary-element micromagnetics for
isolated and interacting grains* (X. Zhao and Y.-M. Chou). Version 0.1.0 includes the solvers evaluated in the paper
and the additional methods in Sections 8–11 of the [user manual](docs/USER_MANUAL.md).

[Documentation](https://earthmagnetism.github.io/ferrofem/) · [Quick start](#quick-start) · [User manual](docs/USER_MANUAL.md) · [Validation](docs/VALIDATION.md) · [Citation](CITATION.cff)

## What it does

- **Discretisation.** Linear (P1) tetrahedral finite elements for exchange, magnetocrystalline anisotropy
  (cubic K₁, K₂ and uniaxial terms) and Zeeman energy; the open-boundary magnetostatic problem by the
  Fredkin–Koehler hybrid method, with the boundary double layer assembled from closed-form Lindholm weights.
  The same Fredkin–Koehler formulation is used by MERRILL, so energies can be cross-checked term by term on
  identical meshes.
- **Consistent energy and gradient.** For the chosen discrete operator the demagnetising gradient is the exact
  gradient of the discrete demagnetising energy (symmetrised operator).
- **Batched minimisation.** Riemannian Barzilai–Borwein descent on many independent columns at once
  (`PureGPUBatchedSolver`, dense operator; `MatrixFreeHybridGPUSolver`, matrix-free), in double or mixed
  precision, on CUDA GPUs or CPUs.
- **Per-state acceptance.** `ferrofem.forc.CheckedSweep` re-evaluates every relaxed state in double precision,
  continues any state that fails the stopping rule, writes a residual log, and stops before the field advances
  if a state cannot be accepted. With the matrix-free solver, single precision acts on the change from a
  double-precision reference state, so rounding errors shrink as a state converges.
- **Interacting grains.** Exact boundary-element blocks for near pairs and dipole + quadrupole moments for
  distant pairs; `ferrofem.multigrain.BlockDiagonalNonIntGPUSolver` gives a matched non-interacting control.
- **FORC tools.** Resampling of irregular reversal-curve data onto a regular grid without extrapolation and
  local quadratic fits (`ferrofem.forc`).
- **Dynamics and energy terms.** Deterministic RK4 and stochastic Heun integration of the
  Landau–Lifshitz–Gilbert equation, prescribed stress, bulk and interfacial DMI and material subdomains.
- **Transition paths and rates.** Eigenvector following, climbing-image geodesic nudged elastic bands
  with FIRE (`FerroFEMBackend.gneb`), and harmonic transition-state theory (`ferrofem.htst`) with
  Riemannian Hessians, damping-dependent Langer attempt frequencies and an optional
  Mel’nikov–Meshkov turnover correction.
- **Meshes and output.** Cubes, spheres, disks and hexagonal platelets, PATRAN mesh input,
  material presets, field diagnostics, ParaView and HTML export.

The paper evaluates deterministic LLG in µMAG #4. The additional stochastic, magnetoelastic,
transition-path and rate methods have separate software tests. See the
[verification guide](docs/USER_MANUAL.md#12-verification) for their scope.

## Installation

Python ≥ 3.9. To install from GitHub in a fresh Python environment, run

```bash
git clone https://github.com/earthmagnetism/ferrofem.git
cd ferrofem
```

From the repository root or unpacked source distribution, install the package and test dependencies.

```bash
python -m pip install ".[gpu,plot,dev]"
```

The base installation (`python -m pip install .`) supports NumPy/SciPy calculations and FORC
post-processing. The `gpu` extra installs PyTorch for batched relaxation on either CPU or CUDA.
For CUDA, install a compatible PyTorch build first. To recreate the manuscript figures from
the research archive, also install the `figures` extra.

To reproduce the tested CPU environment on macOS arm64 with Python 3.12, run
`python -m pip install -c examples/reference/constraints-macos-arm64.txt ".[gpu,plot,dev]"`.
This pins the three numerical dependencies used for the reference output. On the test host
PyTorch 2.16.0 aborted on import with an Xbyak error. The tested build used PyTorch 2.8.0.

## Quick start

```bash
python examples/quickstart_cpu.py              # CPU, about a minute
python examples/quickstart_cpu.py --device cuda
```

The example relaxes a 100 nm magnetite sphere (325 nodes) along a descending field branch for four field
directions at once, with double-precision acceptance of every state. It writes `quickstart_out/branch.csv`
(magnetisation along each field direction) and `quickstart_out/residuals_<session>.csv` (one row per state:
iterations, residual before and after acceptance, accepted flag). The 41 fields and four directions
give 164 accepted states. Example output in `examples/reference/` was generated on Apple silicon
with Python 3.12.13, NumPy 1.26.4, SciPy 1.13.1 and PyTorch 2.8.0. Iteration counts can vary.

## Tests

```bash
python tests/run_all.py --standalone --installed
```

Run this from the repository root or unpacked source distribution to test the installed package. Omit `--installed` to
test the source tree. The standalone suite uses only packaged inputs. Torch parity runs on CPU
when CUDA is unavailable. The FORC regression starts from irregular measurements, checks the
grid masks and densities for five data sets, and reproduces Table 8.
With CPython 3.12 or newer, `python -I tests/check_api.py` runs pytest against the installed package
and maps public Python implementations to the tests that executed them.

For the external cross-checks, set `MERRILL_EXE` to the patched executable (see
`merrill_patches/README.md`) and `FERROFEM_MESH_DIR` to the directory containing
`to_100nm.pat` and `extracted_V/V120_mesh.pat`. Run `python tests/run_all.py --installed --with-merrill`.
Without a suite option, the runner includes external checks when all three files are available.

## Reproducing the calculations

The [validation guide](docs/VALIDATION.md) gives the CPU and CUDA commands and the
reference results. The wheel installs the library. The source tree also includes

- [the field sweep](examples/quickstart_cpu.py) and [reference CSV files](examples/reference/),
- [the CUDA example](examples/cuda/section4.py) and [T4 acceptance log](examples/cuda/reference/residuals.csv),
- [the FORC regression](tests/test_forc_archive_regression.py), two platelet drivers and
  the five datasets used for 30 interacting and uncoupled grains and for 100, 200 and 400 interacting grains,
- [the MERRILL patches and build instructions](merrill_patches/README.md).

The FORC regression recomputes ten density maps from archived irregular samples.
Full magnetic state histories, large simulation runs and manuscript figure workflows
are separate from this software distribution.

## Licence

MIT, see [LICENSE](LICENSE). The three `.patch` files in `merrill_patches/` contain parts of the MERRILL source
code and are distributed under the GNU Affero General Public License v3, not under the MIT licence.

## Citation

If you use ferrofem, cite the version used in your calculations.
GitHub reads the author and version from [CITATION.cff](CITATION.cff).

> Zhao, X., and Chou, Y.-M. (2026). *ferrofem: batched GPU finite-element/boundary-element micromagnetics for
> isolated and interacting grains* (version 0.1.0) [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.25835756

```bibtex
@software{zhao2026ferrofem,
  author    = {Zhao, Xiang and Chou, Yu-Min},
  title     = {ferrofem: batched {GPU} finite-element/boundary-element micromagnetics for isolated and interacting grains},
  version   = {0.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25835756}
}
```

Notes for AI agents are in [AGENTS.md](AGENTS.md).
