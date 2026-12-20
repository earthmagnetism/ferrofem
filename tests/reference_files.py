"""Paths for the optional PATRAN meshes and MERRILL cross-checks."""
import os
from pathlib import Path
from unittest import skipUnless

# Environment variables override the default locations of the external inputs.
_PARENT = Path(__file__).resolve().parents[2]
_MESH = Path(os.environ.get("FERROFEM_MESH_DIR", _PARENT / "mesh data")).resolve()
TO100_PAT = _MESH / "to_100nm.pat"
V120_PAT = _MESH / "extracted_V" / "V120_mesh.pat"
MERRILL_EXE = Path(os.environ.get(
    "MERRILL_EXE", _PARENT / "merrill_2.2.1_patched/build/merrill"
)).resolve()

# Pytest can be run directly in a source archive without the external data.
# An explicitly requested full run is checked strictly in run_all.py.
requires_merrill = skipUnless(
    all(p.is_file() for p in (MERRILL_EXE, TO100_PAT, V120_PAT)),
    "External MERRILL and reference meshes required (MERRILL_EXE, FERROFEM_MESH_DIR)",
)
