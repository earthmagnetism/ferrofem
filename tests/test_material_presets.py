"""Material-preset verification: ferrofem.materials presets vs patched MERRILL 2.2.1.

test_merrill_match.py feeds MERRILL's own Ms, A, K1, K2 into ferrofem, so it checks the energy functional
but not ferrofem's presets. This test checks the presets themselves for the materials used in the series.

Conventions (see ferrofem.materials):
  * magnetite(TC): identical to MERRILL 2.2.1 Magnetite(), including K2.
  * iron(TC): Ms, A, K1 identical to MERRILL 2.2.1 Iron(); K2 = 0 at all temperatures, as MERRILL's source
    comment recommends. MERRILL's code nevertheless sets a nonzero K2 for 282 K < T <= 877 K, so MERRILL
    runs must add 'Set: K2 = 0' after the Material command to use the same constants.
  * MERRILL 2.2.1 writes the iron polynomial coefficients as default-REAL (single-precision) Fortran literals.
    At 590 C the high-order terms (T^9 ~ 1e26) cancel strongly, so this rounding shifts Ms by 1.9e-4,
    A by 1.4e-5 and K1 by 5e-6 relative to the exact decimal coefficients. ferrofem keeps the exact
    coefficients. The test reproduces MERRILL's values by rounding the coefficients to float32 (to <1e-7),
    which pins the discrepancy to this cause, and then allows 5e-4 between ferrofem and MERRILL for iron.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ferrofem import FerroFEM, iron, magnetite, read_pat  # noqa: E402
from test_merrill_match import KB, MERRILL_EXE, TO100_PAT, V120_PAT, _make_vortex, _run_merrill_energy  # noqa: E402
from reference_files import requires_merrill

REL_TOL = 1e-6        # presets are closed-form formulas: they should agree to rounding
REL_TOL_IRON = 5e-4   # MERRILL's single-precision iron coefficients (see module docstring)
ABS_TOL_K = 1e-6      # J/m^3, for constants that are zero


def _f32(c: float) -> float:
    return struct.unpack("f", struct.pack("f", c))[0]


def _merrill_iron_f32(TC: float) -> dict:
    """MERRILL 2.2.1 Iron() Ms, A, K1 evaluated as MERRILL does: float32 literals, float64 arithmetic."""
    r, T = _f32, TC + 273.0
    A = (r(-1.8952e-12) + r(3.0657e-13) * T - r(1.599e-15) * T**2 + r(4.0151e-18) * T**3
         - r(5.3728e-21) * T**4 + r(3.6501e-24) * T**5 - r(9.9515e-28) * T**6)
    Ms = (r(1.75221e6) - r(1.21716e3) * T + r(33.3368) * T**2 - r(0.363228) * T**3 + r(1.96713e-3) * T**4
          - r(5.98015e-6) * T**5 + r(1.06587e-8) * T**6 - r(1.1048e-11) * T**7 + r(6.16143e-15) * T**8
          - r(1.42904e-18) * T**9)
    K1 = (r(54967.1) + r(44.2946) * T - r(0.426485) * T**2 + r(0.000811152) * T**3 - r(1.07579e-6) * T**4
          + r(8.83207e-10) * T**5 - r(2.90947e-13) * T**6) * (r(480.0) / r(456.0))
    return {"Ms": Ms, "A": A, "K1": K1}

# (label, MERRILL Material command, ferrofem preset, constants that follow a ferrofem convention instead of MERRILL)
# (label, Material command, preset, convention, relative tolerance, float32 emulation of MERRILL or None)
CASES = [
    ("Magnetite 20C", "Material: Type=Magnetite, TempC=20", magnetite(20.0), {}, REL_TOL, None),
    ("Magnetite 300C", "Material: Type=Magnetite, TempC=300", magnetite(300.0), {}, REL_TOL, None),
    ("Iron 20C", "Material: Type=Iron, TempC=20", iron(20.0), {"K2": 0.0}, REL_TOL_IRON, _merrill_iron_f32(20.0)),
    ("Iron 590C", "Material: Type=Iron, TempC=590", iron(590.0), {"K2": 0.0}, REL_TOL_IRON, _merrill_iron_f32(590.0)),
]


def _check_params(preset: dict, mer: dict, convention: dict, rel_tol: float, emul: dict | None) -> list[str]:
    bad = []
    if emul is not None:
        for k, v in emul.items():
            rel = abs(v - float(mer[k])) / abs(float(mer[k]))
            ok = rel < 1e-7
            print(f"    [{'ok ' if ok else 'BAD'}] float32-coefficient emulation reproduces MERRILL {k}: rel={rel:.1e}")
            if not ok:
                bad.append(f"{k} (MERRILL not explained by float32 coefficients)")
    for k in ("Ms", "A", "K1", "K2"):
        a = float(preset[k])
        b = float(convention[k]) if k in convention else float(mer[k])
        ok = abs(a - b) <= ABS_TOL_K if b == 0.0 else abs(a - b) / abs(b) <= rel_tol
        note = f"  (convention; MERRILL code gives {float(mer[k]):.6e})" if k in convention else ""
        rel = float("nan") if b == 0.0 else abs(a - b) / abs(b)
        print(f"    [{'ok ' if ok else 'BAD'}] {k:2s}: ferrofem={a: .9e}  MERRILL={b: .9e}  rel={rel:.1e}{note}")
        if not ok:
            bad.append(k)
    return bad


@requires_merrill
def test_presets_match_merrill():
    assert MERRILL_EXE.exists(), f"MERRILL executable not found at {MERRILL_EXE}"
    assert TO100_PAT.exists(), f"Mesh not found: {TO100_PAT}"
    mesh = read_pat(TO100_PAT)
    m_vortex = _make_vortex(mesh.coords)
    failures = []
    for name, cmd, preset, convention, rel_tol, emul in CASES:
        _, mer = _run_merrill_energy(TO100_PAT, cmd, m_vortex)
        assert len(mer) == 4, f"Could not parse MERRILL material line for {name}: {mer}"
        print(f"\n[Preset vs MERRILL 2.2.1] {name}")
        bad = _check_params(preset, mer, convention, rel_tol, emul)
        if bad:
            failures.append(f"{name}: {', '.join(bad)}")
    assert not failures, "ferrofem presets differ from the reference constants: " + "; ".join(failures)


@requires_merrill
def test_iron_k2_zero_override_in_merrill():
    """MERRILL with 'Set: K2 = 0' must reproduce ferrofem's iron K2 = 0 convention end to end.

    Ms, A, K1 are taken from the float32-coefficient emulation of MERRILL, so the comparison isolates the K2
    override; the separate effect of exact vs float32 coefficients on the energy is printed for reference.
    """
    assert MERRILL_EXE.exists(), f"MERRILL executable not found at {MERRILL_EXE}"
    for label, pat in (("to_100nm", TO100_PAT), ("V120", V120_PAT)):
        assert pat.exists(), f"Mesh not found: {pat}"
        mesh = read_pat(pat)
        m_vortex = _make_vortex(mesh.coords)
        preset = iron(590.0)
        mat_f32 = dict(preset)
        mat_f32.update(_merrill_iron_f32(590.0))  # K2 stays 0 (ferrofem convention)
        ours = FerroFEM(mesh, mat_f32).energy_components(m_vortex)
        ours_exact = FerroFEM(mesh, dict(preset)).energy_components(m_vortex)
        mer0, _ = _run_merrill_energy(pat, "Material: Type=Iron, TempC=590\nSet: K2 = 0", m_vortex)
        merK, _ = _run_merrill_energy(pat, "Material: Type=Iron, TempC=590", m_vortex)
        kT = KB * preset["T_K"]
        d_anis = abs(ours["anisotropy"] - mer0["E-Anis"]) / kT
        d_tot = abs(ours["total"] - mer0["E-Tot"]) / kT
        print(f"\n[Iron 590C, K2 = 0 in both, MERRILL-precision Ms/A/K1] {label}: "
              f"|dE_anis| = {d_anis:.2e} kT, |dE_tot| = {d_tot:.2e} kT")
        print(f"  MERRILL default K2 (1.43e4) vs K2 = 0 on this vortex: dE_anis = "
              f"{(merK['E-Anis'] - mer0['E-Anis']) / kT:+.3f} kT")
        print(f"  ferrofem exact vs float32 coefficients on this vortex: dE_tot = "
              f"{(ours_exact['total'] - ours['total']) / kT:+.3f} kT (common offset; cancels largely in barriers)")
        assert d_anis < 1e-3, f"Set: K2 = 0 did not reproduce the K2 = 0 anisotropy energy ({d_anis:.3e} kT)"
        assert d_tot < 1e-2, f"Total energy mismatch {d_tot:.3e} kT"

if __name__ == "__main__":
    test_presets_match_merrill()
    test_iron_k2_zero_override_in_merrill()
    print("\nALL MATERIAL PRESET TESTS PASSED!")
