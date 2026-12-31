#!/usr/bin/env python3
"""Run the verification scripts from a checkout or against an installed wheel."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
TESTS = [
    "tests/test_mesh_fem.py",
    "tests/test_lindholm.py",
    "tests/test_hvp_fd.py",
    "tests/test_merrill_match.py",
    "tests/test_brown_sd.py",
    "tests/test_moreno_overlap.py",
    "tests/test_llg.py",
    "tests/test_stress.py",
    "tests/test_multiphase.py",
    "tests/test_dmi.py",
    "tests/test_anisotropy.py",
    "tests/test_multigrain.py",
    "tests/test_multigrain_hybrid.py",
    "tests/test_matrixfree_reuse.py",
    "tests/test_anisotropy_merge.py",
    "tests/test_reference_state.py",
    "tests/test_multigrain_forc.py",
    "tests/test_forc_archive_regression.py",
    "tests/test_gpu_backend.py",
    "tests/test_release_numerics.py",
    "tests/test_release_batch.py",
    "tests/test_manual.py",
    "tests/test_viz.py",
    "tests/test_htst_extended.py",
    "tests/test_langevin.py",
    "tests/test_vortex_htst.py",
    "tests/test_material_presets.py",
]
EXTERNAL = {"tests/test_material_presets.py", "tests/test_merrill_match.py"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--standalone", action="store_true",
                      help="Use only supplied inputs, excluding external PATRAN and MERRILL checks.")
    mode.add_argument("--with-merrill", action="store_true",
                      help="Require both PATRAN meshes and the external MERRILL executable.")
    parser.add_argument("--installed", action="store_true",
                        help="Import ferrofem from a non-editable installation, ignoring PYTHONPATH.")
    args = parser.parse_args()
    env = os.environ.copy()
    command = [sys.executable, "-W", "error::RuntimeWarning"]
    if args.installed:
        env.pop("PYTHONPATH", None)
        command.extend(["-E", "-s"])
        probe = ("import ferrofem, sysconfig; from pathlib import Path; "
                 "p = Path(ferrofem.__file__).resolve(); print('Testing', p, flush=True); "
                 "assert Path(sysconfig.get_path('purelib')).resolve() in p.parents, p")
        subprocess.run([sys.executable, "-I", "-c", probe], check=True, env=env)
    else:
        env["PYTHONPATH"] = str(ROOT)
    if not args.standalone:
        from reference_files import MERRILL_EXE, TO100_PAT, V120_PAT
        missing = [str(p) for p in (MERRILL_EXE, TO100_PAT, V120_PAT) if not p.is_file()]
        if missing and args.with_merrill:
            parser.error("External inputs missing. Use --standalone or configure MERRILL_EXE "
                         "and FERROFEM_MESH_DIR. Missing: " + ", ".join(missing))
        args.standalone = bool(missing)
    if args.standalone:
        env["FERROFEM_MESH_DIR"] = str(ROOT / "tests" / "data")
        print("Standalone suite excludes external PATRAN meshes and two MERRILL scripts.", flush=True)
    # The parity and block-diagonal tests must run even on CPU-only hosts.
    subprocess.run(command + ["-c", "import torch; print('PyTorch', torch.__version__, flush=True)"],
                   cwd=ROOT, env=env, check=True)
    summary = []
    t_all = time.perf_counter()
    for rel in TESTS:
        if args.standalone and rel in EXTERNAL:
            continue
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        t0 = time.perf_counter()
        print(f"\n==================== {rel} ====================", flush=True)
        proc = subprocess.run(command + [str(path)], cwd=ROOT, env=env)
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        summary.append((rel, ok, dt))
        if not ok:
            print(f"FAILED: {rel} (exit {proc.returncode})", flush=True)
            sys.exit(proc.returncode)

    print("\n================ SUITE SUMMARY ================")
    for rel, ok, dt in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {rel:34s} ({dt:6.2f} s)")
    print(f"Total: {len(summary)}/{len(summary)} passed in {time.perf_counter() - t_all:.2f} s")


if __name__ == "__main__":
    main()
