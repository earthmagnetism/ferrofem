"""Rebuild the paper's grids from raw irregular samples via the installed API.

Use the original paper routines as independent density references and to
summarise the public API's densities. Extracting them via AST avoids importing
the GPU experiment drivers. The test needs only the base installation.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from ferrofem.forc import bracketed_grid, forc_distribution

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "benchmarks/mumag/forc_v3_colab/FORC_v3/9c331f44a581"
COUPLED = RUN / "coupled/checked_68e57889c1486126d7db"
CONTROL = RUN / "control/checked_7d52be205b92ff631ace"

# Reference values rounded to the precision reported in Table 8.
TABLE8 = {
    # (SF, regime): {metric: value}
    (4, "non_interacting"): {"Mrs_Ms_diag": 0.700, "Bc_diag_mT": 21.8, "peak": (20, 0), "ridge_sigma_Bu_mT": 6.8,
                             "profile_FWHM_Bu_mT": 6, "ridge_mean_Bu_mT": -1.3, "neg_to_pos_ratio": 0.10},
    (4, "interacting"): {"Mrs_Ms_diag": 0.555, "Bc_diag_mT": 16.6, "peak": (34, -28), "ridge_sigma_Bu_mT": 25.8,
                         "profile_FWHM_Bu_mT": 58, "ridge_mean_Bu_mT": -10.1, "neg_to_pos_ratio": 0.93},
    (6, "non_interacting"): {"Mrs_Ms_diag": 0.700, "Bc_diag_mT": 21.8, "peak": (20, 0), "ridge_sigma_Bu_mT": 8.5,
                             "profile_FWHM_Bu_mT": 10, "ridge_mean_Bu_mT": -2.0, "neg_to_pos_ratio": 0.07},
    (6, "interacting"): {"Mrs_Ms_diag": 0.555, "Bc_diag_mT": 16.6, "peak": (37, -23), "ridge_sigma_Bu_mT": 24.0,
                         "profile_FWHM_Bu_mT": 60, "ridge_mean_Bu_mT": -6.1, "neg_to_pos_ratio": 0.40},
}
# tolerance = half a unit in the last printed digit
DECIMALS = {"Mrs_Ms_diag": 3, "Bc_diag_mT": 1, "ridge_sigma_Bu_mT": 1, "profile_FWHM_Bu_mT": 0,
            "ridge_mean_Bu_mT": 1, "neg_to_pos_ratio": 2}


def _load_functions(path: Path, names: set[str], ns: dict) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = names - {n.name for n in body}
    assert not missing, f"{path.name}: functions not found: {missing}"
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


def _rebuild(d):
    grid = bracketed_grid(d["B_irreg_mT"], d["M_grid_irreg"], d["B_grid_mT"])
    expected = d["M_grid"]
    np.testing.assert_array_equal(np.isfinite(grid), np.isfinite(expected))
    np.testing.assert_allclose(grid, expected, atol=1e-13, rtol=0, equal_nan=True)
    return grid


@lru_cache(maxsize=1)
def _metrics():
    ns = {"np": np, "math": math}
    _load_functions(ROOT / "benchmarks/colab_plate_cluster.py", {"compute_forc_distribution"}, ns)
    _load_functions(ROOT / "benchmarks/colab_plate_cluster_nonint_control.py",
                    {"_diag_hysteresis_metrics", "compute_forc_metrics"}, ns)
    reference = ns["compute_forc_distribution"]

    def public_density(x, grid, sf):
        ref, bc, bu = reference(x, grid, sf)
        rho = forc_distribution(x, grid, sf)
        np.testing.assert_allclose(rho, ref, atol=1e-13, rtol=0, equal_nan=True)
        return rho, bc, bu

    ns["compute_forc_distribution"] = public_density
    with np.load(COUPLED / "forc_cluster30_t4_o4.npz") as d_int, \
            np.load(CONTROL / "forc_cluster30_nonint_o4.npz") as d_non:
        for key in ("B_irreg_mT", "B_grid_mT", "rev_indices", "dirs"):
            np.testing.assert_array_equal(d_int[key], d_non[key])
        B = d_int["B_grid_mT"]
        data = {"non_interacting": _rebuild(d_non), "interacting": _rebuild(d_int)}
    out = {}
    for sf in (4, 6):
        for regime, M in data.items():
            assert np.count_nonzero(np.isfinite(M.diagonal())) == 113
            out[(sf, regime)] = ns["compute_forc_metrics"](B, M, sf=sf)[0]
    return out


def test_large_forc_archives():
    for n in (100, 200, 400):
        folder = ROOT / "benchmarks/mumag/cluster100_o1" / f"{868*n}_o1"
        with np.load(folder / f"forc_cluster{n}_o1.npz") as data:
            grid = _rebuild(data)
            for sf in (4, 6):
                rho = forc_distribution(data["B_grid_mT"], grid, sf)
                np.testing.assert_allclose(rho, data[f"rho_sf{sf}"], atol=1e-13, rtol=0, equal_nan=True)


def test_archive_matches_summary_json():
    """Recomputed metrics equal those stored in the run's own summary, to every stored digit."""
    summary = json.loads((CONTROL / "summary_cluster30_nonint_control.json").read_text())
    got = _metrics()
    for (sf, regime), m in got.items():
        ref = summary["comparisons"][f"SF{sf}"][regime]
        for k, v in ref.items():
            assert m[k] == v, f"SF{sf} {regime} {k}: recomputed {m[k]} != archived {v}"


def test_table8_matches_archive():
    """Every entry of Table 8 equals the recomputed value, rounded as printed."""
    got = _metrics()
    for key, row in TABLE8.items():
        m = got[key]
        assert (round(m["peak_Bc_mT"]), round(m["peak_Bu_mT"])) == row["peak"], (key, "peak")
        for k, dec in DECIMALS.items():
            assert abs(m[k] - row[k]) <= 0.5 * 10 ** (-dec) + 1e-12, (key, k, m[k], row[k])


if __name__ == "__main__":
    test_archive_matches_summary_json()
    test_table8_matches_archive()
    test_large_forc_archives()
    print("Table 8, five grids and ten density maps reproduced from irregular samples.")
