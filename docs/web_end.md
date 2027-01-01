## Function overview

| Task | Functions and classes |
|---|---|
| Meshes | `make_sphere_mesh`, `make_cube_mesh`, `make_disk_mesh`, `read_pat`, `merge_meshes` |
| Materials | `magnetite`, `iron`, `hematite`, `titanomagnetite`, `pyrrhotite`, `greigite`, `permalloy`, `cobalt` |
| Model of one state | `make_model`, `FerroFEM`: `eg`, `relax`, `energy_components`, `set_field` |
| Batches | `PureGPUBatchedSolver`, `MatrixFreeHybridGPUSolver`, `forc.CheckedSweep`, `multigrain.BlockDiagonalNonIntGPUSolver` |
| FORC | `forc.bracketed_grid`, `forc.forc_distribution`, `forc.to_coercivity_interaction` |
| Dynamics | `integrate_llg`, `integrate_langevin_llg` |
| Stress | `uniaxial_stress_tensor`, `stress_tensor_from_voigt` |
| Paths, saddles and rates | `FerroFEMBackend.gneb`, `follow`, `compute_htst`, `compute_htst_multi_alpha` |
| Output | `export_vtu`, `export_vtu_series`, `export_html`, `compute_field_diagnostics` |

`help(name)` in Python shows the arguments of each one.

## Reproducing the paper

| Command | Result |
|---|---|
| `python tests/test_forc_archive_regression.py` | five FORC data sets, ten density maps and Table 8 |
| `python examples/cuda/section4.py` | the 246 accepted states of the sphere example, on a CUDA GPU |
| `python tests/run_all.py --installed --with-merrill` | energy comparison with MERRILL, which is installed separately |

The [validation guide](https://github.com/earthmagnetism/ferrofem/blob/main/docs/VALIDATION.md) lists the reference results. The [MERRILL notes](https://github.com/earthmagnetism/ferrofem/blob/main/merrill_patches/README.md) describe the build used for the comparison.

## Related packages

- [symbarrier](https://earthmagnetism.github.io/symbarrier/) finds the barrier network of a single grain from its symmetry.
- [certbarrier](https://earthmagnetism.github.io/certbarrier/) proves an upper bound on the barrier along a computed path.

## Citation and licence

Zhao, X., and Chou, Y.-M. (2026). *ferrofem: batched GPU finite-element/boundary-element micromagnetics for isolated and interacting grains* (version 0.1.0) [Computer software]. Zenodo. [doi.org/10.5281/zenodo.25835756](https://doi.org/10.5281/zenodo.25835756)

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

`CITATION.cff` holds the current reference. Notes for AI agents: [AGENTS.md](https://github.com/earthmagnetism/ferrofem/blob/main/AGENTS.md) and [llms.txt](llms.txt).

The package is under the MIT licence. The three `.patch` files in `merrill_patches/` contain parts of MERRILL and are under the GNU AGPL v3. MERRILL itself is not included, and the package does not need it.
