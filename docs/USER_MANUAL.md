# ferrofem v0.1.0 user manual

This manual covers the parts of `ferrofem` described in the accompanying paper: building a model, relaxing
batches of states on a CPU or GPU, accepting every state in double precision along a field history, interacting
grains and FORC post-processing. Sections 8–11 cover dynamics, prescribed stress, transition paths
and attempt frequencies. The paper evaluates the deterministic LLG solver in µMAG #4. The
stochastic, magnetoelastic, transition-path and rate methods have separate software tests.

Units are SI throughout (metres, tesla, J/m³); energies and gradients are reported in k_BT when `in_kT=True`
(the default for relaxation).

## 1. Meshes

| Function | Makes |
|---|---|
| `make_sphere_mesh(diameter_m, n_sub=2, n_rad=2)` | sphere from a subdivided icosahedron (`n_sub`) with `n_rad` radial layers; 325, 1,927, 2,569, 10,249 nodes for (2,2), (3,3), (3,4), (4,4) |
| `make_cube_mesh(length_m, n)` | cube with n cells per edge |
| `make_disk_mesh(...)` | thin disks and films (see docstring) |
| `read_pat(path, scale=1e-6)` | PATRAN neutral file, as used by MERRILL (`scale` converts file units to metres) |
| `merge_meshes(meshes, shifts)` | several grains in one mesh, one subdomain per grain |

A `TetMesh` holds `coords` (N, 3), `tets` (M, 4), `subdomains`, `node_vols` (lumped nodal volumes) and
boundary data. The hexagonal-platelet clusters of the paper are built by
`benchmarks/colab_plate_cluster.build_chaotic_plate_cluster`.

**Resolution.** Keep element edges at or below the magnetostatic exchange length √(2A/(μ₀M_s²))
(9.6 nm for magnetite at 20 °C) where vortex cores or walls must be resolved, and check results under
refinement. Thin films need a vertical edge in every element (paper, Section 5.4).

## 2. Materials and models

```python
from ferrofem import magnetite, iron, make_model
mat = magnetite(20.0)          # temperature in °C; dict with Ms, A, K1, K2, alpha, T_K
model = make_model(mesh, mat, device="cpu")   # or "cuda", or "auto"
E, g = model.eg(m, in_kT=True)                # energy and gradient for nodal unit vectors m (N, 3)
m, E, gnorm, it = model.relax(m, tol=1e-4)    # single-state Riemannian Barzilai–Borwein descent
```

The material library also has `hematite`, `titanomagnetite`, `pyrrhotite`, `greigite`, `permalloy` and `cobalt`.
A crystal orientation is given by a rotation matrix in the material dict (`crystal_R`, columns = crystal axes
in the mesh frame); for several grains pass `materials_by_subdomain={1: mat1, 2: mat2, ...}`.
`demag_backend="hybrid"` selects the near/far operator for interacting grains (Section 3.3 of the paper).

## 3. Batched relaxation

A batch is K independent columns. Magnetisation components are tensors of shape (N, K); the applied field is
a (3, K) tensor in tesla, one field per column.

```python
import torch
from ferrofem import PureGPUBatchedSolver, MatrixFreeHybridGPUSolver
solver = PureGPUBatchedSolver(model, device="cuda", precision="mixed")   # dense operator
# solver = MatrixFreeHybridGPUSolver(model, device="cuda", precision="mixed")  # no dense G_sym
Mx, My, Mz, iters = solver.relax_batch(Mx, My, Mz, B, tol=1e-4, maxit=800, tol_mode="rms")
```

- `tol_mode="rms"` stops a column when ‖g_tan‖/√N < tol (k_BT); `"l2"` uses ‖g_tan‖.
- `precision="mixed"` stores the dense demagnetising operator in single precision; always use it together with
  the double-precision acceptance of Section 4.
- Memory: the dense solver stores (ΣN_i)² entries for all nodes of the calculation; the matrix-free solver does
  not, and is the one to use for large assemblies.
- The same classes run on `device="cpu"`. For meshes below about 1,000 nodes one CPU thread is faster than a
  T4 GPU unless many states are batched (paper, Table S3).

## 4. Field histories with per-state acceptance

```python
from ferrofem.forc import CheckedSweep
verifier = PureGPUBatchedSolver(model, device="cuda", precision="fp64")
sweep = CheckedSweep(solver, verifier, "logs", retry=4000)
for B in field_steps:                       # each B is (3, K)
    Mx, My, Mz, _ = sweep(Mx, My, Mz, B, context="label", tol=1e-4, maxit=800, tol_mode="rms")
print(sweep.stats())
```

After each relaxation `CheckedSweep` recomputes every column's RMS tangential gradient with the
double-precision verifier, continues failing columns with the verifier (tolerance halved, at most `retry`
iterations), and appends one row per state to `logs/residuals_<session>.csv`:
`call, stage, column_id, plate, Bx_T, By_T, Bz_T, iterations, first_rms, extra_iterations, final_rms, tol, accepted`.
If any state remains above the tolerance it saves the states to `unresolved_<session>_<call>.npz` and raises
`RuntimeError` instead of advancing the field. Large coupled assemblies can need a larger `retry` (paper,
Table 9: up to 4,714 continuation iterations at 400 platelets).

With `MatrixFreeHybridGPUSolver` in both roles, a mixed-precision solver works with a reference state. The
double-precision verifier supplies the magnetostatic potential of the current state, and single precision acts
only on the change from it. The reference is renewed every `refresh` iterations (50 by default), in the same
evaluation that tests the residual. Rounding errors then shrink as a state converges. `maxit` limits the
iterations before double-precision continuation; states that switch during a field step can need 1,000 or more, so
use a larger value (for example `maxit=1500`) for interacting assemblies. `refresh=None` relaxes the whole batch in
one mixed-precision pass. The dense and block-diagonal solvers always do so.

The stopping rule is evaluated over all nodes of a column. For a coupled assembly this is the whole cluster,
so an individual grain can exceed the tolerance; check per-grain residuals where that matters.

## 5. Interacting grains and the non-interacting control

`make_model(..., materials_by_subdomain=..., demag_backend="hybrid")` couples all grains, with exact
boundary-element blocks for near pairs and dipole + quadrupole moments for distant pairs. Check the near/far
cut-off against the dense operator for a new geometry (paper, Section 5.6).

Each grain can have its own crystal axes and constants. The batched solvers evaluate the anisotropy of all grains
with the same constants in one step when the grains share no node, and use separate steps for the others.

`ferrofem.multigrain.BlockDiagonalNonIntGPUSolver(plate_meshes, plate_rots, device, precision, material)` relaxes
the same grains with all inter-grain terms removed, as tensors of shape (P, N_plate, K), and works with
`CheckedSweep`; its residuals are evaluated per grain. Use equal node counts, one rotation per grain and a common
material with cubic anisotropy. Install the PyTorch extra for this module. Call
`solver.verify_parity()` to compare the first and last plates with separate CPU energy and gradient
evaluations. For more general anisotropy or DMI use separate single-grain models for the control.

## 6. FORC post-processing

```python
from ferrofem.forc import bracketed_grid, forc_distribution, to_coercivity_interaction
M_grid = bracketed_grid(B_irreg, M_irreg, B_grid)   # resample, NaN where data do not bracket a point
rho = forc_distribution(B_grid, M_grid, sf=4)        # local quadratic fit, (2 sf + 1)² window
Bc, Bu = to_coercivity_interaction(B_grid, i, j)
```

Both field arrays must increase strictly. Enter missing data as NaN. The diagonal of `M_irreg`
stores the measured descending branch. `bracketed_grid` interpolates it independently between
the first and last measured reversal fields. For B > Br the routine interpolates along return
curves, then across at least two reversal curves. It leaves unsupported values as NaN.
For an output field step ΔB, a full square fit window requires B_c ≥ SF × ΔB to clear the
diagonal (8 or 12 mT for SF 4 or 6 on a 2 mT grid). Other boundaries and missing samples
can further reduce the fit window. The fit uses finite samples and requires full rank.

## 7. Output and visualisation

`export_vtu`, `export_vtu_series` write ParaView files; `export_html` writes a standalone interactive viewer.

## 8. Deterministic and stochastic LLG

The following example uses an 8 nm cube and a 20 mT field. Each row of `m0` is a unit spin.
Time is in seconds, temperature in kelvin and Gilbert damping `alpha` is dimensionless.
The material preset takes a temperature in °C.

```python
import numpy as np
import ferrofem as ff

mesh = ff.make_cube_mesh(8e-9, 2)
model = ff.FerroFEM(mesh, ff.magnetite(20.0))
m0 = np.tile([1., 0., 0.], (mesh.n_nodes, 1))
options = dict(dt=1e-14, n_steps=20, alpha=0.1, B_ext=np.array([0., 0., .02]), record_every=5)
det = ff.integrate_llg(model, m0, **options)
thermal = ff.integrate_langevin_llg(model, m0, T_K=293.15, seed=17, **options)
assert thermal.times_s.shape == det.times_s.shape == (5,)
np.testing.assert_allclose(np.linalg.norm(thermal.m_final, axis=1), 1., atol=1e-12)
```

`integrate_llg` uses RK4 with renormalisation. `integrate_langevin_llg` uses a Stratonovich
Heun step and a seeded random generator. The integrator temperature sets the noise level
while the model's material parameters remain fixed. Check time-step convergence and use
independent seeds for ensemble averages. The applied field (T) may be a vector, a nodal
array or a function of time in seconds. It is added to any field set on the model.

Both return an `LLGTrajectory` with `times_s`, `energies_J`, `mean_m` (one three-vector per
recorded time) and `m_final` (N × 3). The deterministic mean uses nodal volumes. The stochastic
mean uses nodal magnetic moments. The weights agree for uniform saturation magnetisation.
The initial and final times are always recorded.

## 9. Prescribed stress, DMI and material subdomains

Specify mechanical stress in Pa and magnetostriction as dimensionless strain. The helpers
convert stress into the symmetric energy-density tensor S in J/m³ required by `stress_tensor`.
The contribution is Σᵢ Vᵢ mᵢᵀ Sᵢ mᵢ. This is a prescribed load without an elasticity solve.

```python
import numpy as np
import ferrofem as ff

mesh = ff.make_cube_mesh(12e-9, 2)
S = ff.uniaxial_stress_tensor(mesh.n_nodes, 20e6, (1., 0., 0.), 35e-6)
mat = dict(ff.magnetite(20.), D_bulk=1e-4, D_int=2e-4)
model = ff.FerroFEM(mesh, mat, stress_tensor=S)
m = np.tile([1., 0., 0.], (mesh.n_nodes, 1))
terms = model.energy_components(m)
np.testing.assert_allclose(terms["stress"], -1.5 * 35e-6 * 20e6 * mesh.total_volume, rtol=1e-12)
```

For varying stress, pass an N × 6 array ordered xx, yy, zz, yz, xz, xy to
`stress_tensor_from_voigt(sigma_voigt, lam100, lam111)`. For uniform stress use a six-vector
and pass the first returned matrix to the model. Bulk and interfacial Dzyaloshinskii–Moriya
coefficients are in J/m². The interface normal is z. Both batched solvers take each column's
applied field from `B_vec`. For several phases, supply `materials_by_subdomain` with an entry for
each element label. Specify DMI on the base material and stress on the model.

## 10. Transition paths and saddle points

`FerroFEMBackend` exposes `energy_kT(m)`, `relax(m)` and `gneb(start, end)`. The first returns
E/(k_BT), the second returns the relaxed state and that scalar. Provide two relaxed endpoints
on the same mesh, each an N × 3 array of unit spins. This example isolates coherent rotation
in one tetrahedron with equal nodal volumes. It omits magnetostatics to give a known barrier
KᵤV and an input for Section 11.

```python
import numpy as np
import ferrofem as ff
from ferrofem.mesh import build_tet_mesh

mesh = build_tet_mesh(6e-9 * np.vstack((np.zeros(3), np.eye(3))), [[0, 1, 2, 3]])
mat = dict(Ms=4.8e5, A=1.33e-11, K1=0., Ku=2e4, Ku2=5e4, T_K=300.)
be = ff.FerroFEMBackend(mesh, mat, device="cpu", use_demag=False)
z = np.tile([0., 0., 1.], (mesh.n_nodes, 1))
x = np.tile([1., 0., 0.], (mesh.n_nodes, 1))
initial = [np.cos(t)*z + np.sin(t)*x for t in np.linspace(0., np.pi, 7)]
path = be.gneb(z, -z, init_band=initial, tol_f=1e-8, max_iter=500)
if not path["converged"]:
    raise RuntimeError(path["fmax"])
saddle = path["band"][path["i_max"]]
np.testing.assert_allclose(path["barrier_kT"], mat["Ku"]*mesh.total_volume/be.kT, rtol=1e-10)
```

The climbing-image geodesic nudged elastic band (CI-GNEB) uses FIRE optimisation. With
`init_band=None`, `n_images` includes the fixed endpoints. Exactly antipodal spins admit
several arcs. The default seed projects the least-aligned Cartesian axis onto the tangent
plane. Provide `init_band` with both endpoints to study a particular path. Vary seeds and
image counts to assess path dependence. The spring constant `k_spring` and force thresholds
`tol_f` and `ci_gate` use reduced energies and angles in radians. FIRE steps have no physical
time scale.

The result contains the images (`band`), their reduced energies (`energies_kT`), the highest
interior energy index (`i_max`), the forward barrier (`barrier_kT`, highest energy minus initial
energy), `iters`, the maximum image force norm (`fmax`) and `converged`. Multiply reduced
energies by `be.kT` to obtain joules. Only use a converged path for a barrier estimate.

For saddle refinement, call `ff.follow(model, m, u3, k=6, R=0.04, gtol=1e-4)` with an
approximate saddle and a tangent direction (both N × 3). It returns the state, reduced energy,
gradient norm, low eigenvalues, iteration count and convergence flag. Check stationarity and
that exactly one mode is negative. Descend on both sides of the unstable direction to verify
which minima the saddle connects.

## 11. HTST and damping-dependent attempt frequencies

Continue with the minimum and saddle from Section 10. Use the same model, mesh, field and
temperature for both. This calculation describes one saddle and one escape channel.

```python
result = ff.compute_htst(be.model, z, saddle, alpha=.1, mode="fm", regime="ihd")
turn = ff.compute_htst(be.model, z, saddle, alpha=.1, regime="turnover")
sweep, ev_min = ff.compute_htst_multi_alpha(be.model, z, saddle, alphas=[.01, .1, .5])
np.testing.assert_allclose(result.f0_Hz, sweep[.1].f0_Hz, rtol=1e-10)
assert 0. < turn.turnover_factor <= 1.
print(result.delta_E_J, result.delta_E_kT, result.f0_Hz, result.tau0_s)
```

Check tangent gradients before calling `compute_htst`. It checks the negative eigenvalue
count after excluding modes within `zero_tol` times the largest absolute eigenvalue at
each state (default 10⁻¹⁰). Inspect near-zero modes and their sensitivity to mesh and tolerance.

For non-degenerate states the harmonic transition-state theory (HTST) prefactor is
f₀ = λ₊ Ω₀/(2π). Langer's unstable growth rate λ₊ depends on damping. Ω₀ is the square root of
the ratio of the minimum Hessian determinant to the absolute saddle determinant.
`assemble_dense_riemann_hessian(model, m, in_kT=False)` returns the 2N × 2N tangent Hessian
in joules per squared radian and the N × 3 × 2 local basis. One dense FP64 Hessian takes
32N² bytes before eigensolver workspace. Reuse `ev_min` only for the same state and model.
`compute_htst_multi_alpha` implements the ferromagnetic intermediate-to-high damping case.

| HTSTResult field | Meaning |
|---|---|
| `delta_E_J`, `delta_E_kT` | Barrier in J and in units of k_BT |
| `lambda_plus`, `omega_0` | Growth rate in s⁻¹ and determinant factor |
| `f0_Hz`, `tau0_s` | Attempt frequency in Hz and its reciprocal in s |
| `n_zero_min`, `n_zero_sp` | Numbers of excluded modes |
| `min_eigs_lowest`, `sp_eigs_lowest` | Up to six lowest tangent eigenvalues at each state |
| `turnover_factor`, `regime`, `mode`, `alpha` | Multiplier, regime, magnetic model and damping |

`regime="ihd"` uses the intermediate-to-high damping prefactor. The optional
`regime="turnover"` multiplies it by the Mel’nikov–Meshkov factor using the estimate
δ = 2α max(ΔE/(k_BT), 0) for reduced energy loss, without integrating a dissipative orbit.
An Arrhenius waiting time for one saddle also includes the factor exp(ΔE/(k_BT)).
The small barrier in this example serves a numerical check.

The default mode is ferromagnetic (`fm`) unless the material selects another mode.
`mode="ferrimag"` accepts effective damping and `gamma_e_eff` in rad s⁻¹ T⁻¹ from
`ferrimag_effective_params`. At angular-momentum compensation this reduction is singular.
`mode="afm"` uses an effective inertial rate with exchange field `H_E_T` in T and sublattice
magnetisation `M_sub` in A/m. Both reductions use a single nodal order parameter.
Check the prefactor against spatial resolution before interpreting it quantitatively.

## 12. Verification

From the unpacked source archive, install the extras listed in the README and run
`python tests/run_all.py --standalone --installed`. This suite uses the packaged inputs.
`python -I tests/check_api.py` also lists the tests that execute each public Python
implementation on a non-editable installation with CPython ≥ 3.12. This records execution
coverage. Each assertion has a narrower numerical scope.

| Capability | Tests in the source archive | Evidence |
|---|---|---|
| Mesh, FEM/BEM, derivatives | `test_mesh_fem`, `test_lindholm`, `test_hvp_fd`, `test_release_numerics` | Geometry, quadrature, finite differences, cache identity |
| Energy terms, subdomains | `test_stress`, `test_dmi`, `test_multiphase`, `test_anisotropy` | Prescribed fields and derivatives |
| Interactions and batching | `test_multigrain*`, `test_matrixfree_reuse`, `test_gpu_backend`, `test_release_batch` | Operator and column parity, stopping and recovery |
| FORC | `test_forc_archive_regression`, `test_multigrain_forc` | Mixed derivative, missing values, five grids and ten density maps |
| LLG | `test_llg`, `test_langevin` | Precession, damping, zero-noise limit, thermal statistics |
| CI-GNEB and saddle search | `test_release_numerics`, `test_vortex_htst` | Coherent barrier, displaced image, vortex workflow |
| HTST | `test_brown_sd`, `test_htst_extended`, `test_moreno_overlap`, `test_release_numerics` | Single-domain limits, damping, effective models and mesh comparisons |
| Visualisation | `test_viz` | Field identities, vortex diagnostics and file contents |
| External comparisons | `test_merrill_match`, `test_material_presets` | MERRILL energies and material constants with external inputs |

Torch tests report the actual device. CUDA execution requires suitable hardware and a
CUDA-enabled installation. FORC regression reprocesses stored measurements. It does not
repeat the original assembly simulations.

## 13. Troubleshooting

- **`RuntimeError: Unresolved state`**: inspect the saved `unresolved_*.npz`; raise `retry`, reduce the field
  step, or use `precision="fp64"` for the primary solver.
- **Out of GPU memory**: use `MatrixFreeHybridGPUSolver` or a smaller batch.
- **MERRILL comparisons**: build MERRILL with `merrill_patches/build_merrill.sh`; use identical PATRAN meshes and,
  for iron, `Set: K2 = 0` after `Material: Type=Iron`.
