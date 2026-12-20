# Verifying ferrofem 0.1.0

Run the commands from the repository root after installing the package with the
`gpu`, `plot` and `dev` extras. The [manual](USER_MANUAL.md#12-verification)
maps each part of the solver to the tests that exercise it.

## CPU

```bash
python tests/run_all.py --standalone --installed
python -I tests/check_api.py
python -I examples/quickstart_cpu.py
```

The first command runs 23 scripts with the packaged inputs. The second requires
CPython 3.12 or newer. It reports which Python implementations pytest reached.
On the reference installation, 57 tests passed, four external tests were skipped
and 105 distinct public implementations were exercised. Execution coverage alone
does not establish numerical accuracy. See the [MERRILL instructions](../merrill_patches/README.md)
to include the external comparisons.

The quick start relaxes a 325-node magnetite sphere at 41 fields in four
directions. The reference run accepted all 164 states. The [CPU reference
files](../examples/reference/) include the numerical dependency versions used
on macOS arm64. Iteration counts can depend on the hardware and libraries.

## FORC post-processing

```bash
python -I tests/test_forc_archive_regression.py
```

This check requires only the base installation. It reconstructs five regular
grids from irregular field samples and checks ten density maps at smoothing
factors 4 and 6. The 30-grain interacting and uncoupled runs share the sampling
fields and directions. The 100-, 200- and 400-grain datasets each contain a
single field direction. This test covers post-processing of saved measurements.
Generating new magnetisation histories requires the micromagnetic solvers.

## CUDA

Use a CUDA-enabled PyTorch installation and a compatible GPU. The first two
scripts can also run on CPU. The preflight command below requires CUDA, as do
the final two examples.

```bash
python -I -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -I -W error::RuntimeWarning tests/test_gpu_backend.py
python -I -W error::RuntimeWarning tests/test_release_batch.py
python -I -W error::RuntimeWarning examples/cuda/gpu_htst.py
python -I -W error::RuntimeWarning examples/cuda/section4.py
```

The [reference run](../examples/cuda/reference/audit.json) used a Tesla T4,
PyTorch 2.14.1+cu130 and CUDA 13.0. All four scripts passed. The maximum relative
difference between CPU and GPU for the three HTST quantities across damping
values 0.01, 0.1 and 0.5 was 1.82 × 10⁻¹² for the specified cube.

The mixed-precision sphere example has 2,569 nodes, 41 fields and six directions.
Double-precision verification accepted 245 of 246 states on the first pass. At
zero field, one state required 635 additional iterations. All final RMS residuals
were below 0.001. The [per-state log](../examples/cuda/reference/residuals.csv)
records this run. New logs are written to `sweep_logs/`.

The hashes in the reference run identify the original tested wheel and result
archive. Packaging metadata and file timestamps can change the hash of a local
build even with identical solver sources.
