# MERRILL cross-checks for ferrofem

The external comparison uses MERRILL 2.2.1 at revision `568f96f` with H2Lib disabled.
The first two patches adjust boundary-element assembly. The third evaluates the
polynomial coefficients in `Magnetite()` and `Iron()` in double precision.

## Build

Supply a source archive with a top-level `merrill_src/` directory at the specified revision.
The upstream source and the two PATRAN meshes are external inputs. On Linux, install
CMake, GNU Fortran, Make and patch. Build on the target system to match its glibc.

```bash
# From this directory
bash build_merrill.sh merrill_src_568f96f.tgz ./merrill
export MERRILL_EXE="$PWD/merrill"
export FERROFEM_MESH_DIR=/path/to/meshes
cd ..
python tests/run_all.py --installed --with-merrill
```

The mesh directory must contain `to_100nm.pat` and `extracted_V/V120_mesh.pat`.
Pass `--no-0003` to the build script to reproduce the two-patch comparison below.

## Material constants (gfortran 13.3, x86_64)

Constants printed by MERRILL against `ferrofem.materials` (relative difference):

| Material | Build | Ms | Aex | K1 | K2 |
|---|---|---:|---:|---:|---:|
| Iron 590 °C | 0001+0002 | 1.9e-4 | 1.4e-5 | 4.7e-6 | (set to 0) |
| Iron 590 °C | 0001+0002+0003 | 0 | 0 | 0 | (set to 0) |
| Magnetite 20 °C | 0001+0002 | 2.5e-8 | 2.0e-8 | 6.2e-7 | 2.6e-7 |
| Magnetite 20 °C | 0001+0002+0003 | 0 | 0 | 6.7e-16 | 0 |

Energies of one fixed vortex state on sphere100 (sub3_rad4), 0003 against 0001+0002 built with the same compiler:
iron 590 °C total +8.8e-5 (demag +3.9e-4, exchange -1.4e-5); magnetite 20 °C total +6.7e-8. Nothing else changes.

For these iron comparisons, use `Set: K2 = 0` after `Material: Type=Iron`.

## Relaxation settings

With MERRILL's default stopping criteria (FTolerance 1e-8, GTolerance 1e-14) relaxations of vortex states in a sphere
stop on the nearly flat vortex-rotation direction, up to about 3 kT above the minimum. The ferrofem comparison used these settings.

```
Set: MaxEnergyEvaluations = 100000
ConjugateGradient
Set: FTolerance = 1e-15
Set: GTolerance = 1e-20
Set: MaxRestarts = 50
```

On sphere100 Fe590, K1 = 0, [111] seed: default 1169.98 kT; FTolerance 1e-11 with one restart 1169.93 kT; the
settings above 1168.0659 kT, equal to the MERRILL energy of the ferrofem minimum (1168.0659 kT). ferrofem relaxed from
the default MERRILL end state descends to the same ferrofem minimum (1168.0645 kT).

## Licence

MERRILL is distributed under the GNU Affero General Public License v3. The three `.patch` files in this folder contain
parts of its source code and are distributed under that licence, not under the MIT licence of `ferrofem`.
