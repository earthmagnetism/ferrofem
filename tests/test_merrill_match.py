"""Verification test: term-by-term energy match against patched MERRILL 2.2.1 on 3D vortex fields.

Meshes: to_100nm.pat (truncated octahedron) and V120_mesh.pat (natural CT grain, non-convex).
Materials: Magnetite 20 C and Iron 590 C.

This test checks the energy functional only: ferrofem is given the Ms, A, K1, K2 that MERRILL prints
for the same Material command. Whether ferrofem's own presets (ferrofem.materials) reproduce those
parameters is checked separately in test_material_presets.py."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile
import numpy as np
from ferrofem import read_pat, FerroFEM, normalize, magnetite, iron

from reference_files import MERRILL_EXE, TO100_PAT, V120_PAT, requires_merrill
KB = 1.380649e-23

# Material summary line printed by MERRILL 2.2.1: magnetite uses 'K1, K2, lambda_s', iron uses 'k1, k2'
MAT_LINE_RE = re.compile(
    r"Ms,\s*Aex,\s*[Kk]1,\s*[Kk]2[^=\n]*=\s*([-+]?\S+)\s+([-+]?\S+)\s+([-+]?\S+)\s+([-+]?\S+)"
)


def _make_vortex(coords: np.ndarray, axis=(0.2, -0.3, 0.93), rc_m: float = 12e-9) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a /= np.linalg.norm(a)
    r = coords - coords.mean(axis=0)
    rp = r - (r @ a)[:, None] * a
    d = np.linalg.norm(rp, axis=1) + 1e-30
    m = np.cross(a, rp) / d[:, None] + a[None, :] * (2.5 * np.exp(-((d / rc_m) ** 2)))[:, None]
    return normalize(m)


def _run_merrill_energy(pat_path: Path, mat_cmd: str, m_field: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    """Run patched MERRILL 2.2.1 on a prescribed nodal magnetization field (N, 3) and return (energies_J, mat_params)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        mesh_link = tmp_p / "mesh.pat"
        mesh_link.symlink_to(pat_path)
        dat_file = tmp_p / "state.dat"
        # MERRILL .dat format: N lines of mx my mz (space separated)
        np.savetxt(dat_file, m_field, fmt="%.16e")
        mscr = tmp_p / "run.mscr"
        mscr.write_text(
            f"Set: MaxMeshNumber = 1\n"
            f"ReadMesh: mesh=1, filename={mesh_link}\n"
            f"{mat_cmd}\n"
            f"Set: ExchangeCalculator = 1\n"
            f"ReadMagnetization: filename={dat_file}\n"
            f"ReportEnergy\n"
            f"End\n"
        )
        out = subprocess.check_output([str(MERRILL_EXE), str(mscr)], text=True, stderr=subprocess.STDOUT)

        m_mat = MAT_LINE_RE.search(out)
        mat_parsed = {}
        if m_mat is not None:
            mat_parsed = {
                "Ms": float(m_mat.group(1)),
                "A": float(m_mat.group(2)),
                "K1": float(m_mat.group(3)),
                "K2": float(m_mat.group(4)),
            }

        # Parse the "Energies in units of J:" block
        idx_j = out.find("Energies in units of J:")
        assert idx_j != -1, f"Failed to find Joules block:\n{out[-1000:]}"
        sub = out[idx_j:]
        en = {}
        for line in sub.splitlines():
            m_en = re.match(r"\s*(E-Anis|E-Exch|E-Demag|E-Tot)\s+([-+]?\d+\.\d+[Ee][-+]?\d+)", line)
            if m_en:
                en[m_en.group(1)] = float(m_en.group(2))
                if m_en.group(1) == "E-Tot":
                    break
        assert len(en) == 4, f"Incomplete Joules block: {en}"
        return en, mat_parsed


def _compare_case(name: str, pat_path: Path, mat_cmd: str, mat_base: dict):
    mesh = read_pat(pat_path)
    m_vortex = _make_vortex(mesh.coords)
    mer, mat_merrill = _run_merrill_energy(pat_path, mat_cmd, m_vortex)
    assert len(mat_merrill) == 4, f"Could not parse MERRILL material line for {name}: {mat_merrill}"
    mat_use = dict(mat_base)
    mat_use.update(mat_merrill)
    model = FerroFEM(mesh, mat_use)
    ours = model.energy_components(m_vortex)

    rel = {
        "exch": abs(ours["exchange"] - mer["E-Exch"]) / max(abs(mer["E-Exch"]), 1e-30),
        "demag": abs(ours["demag"] - mer["E-Demag"]) / max(abs(mer["E-Demag"]), 1e-30),
        "anis": abs(ours["anisotropy"] - mer["E-Anis"]) / max(abs(mer["E-Anis"]), 1e-30),
        "tot": abs(ours["total"] - mer["E-Tot"]) / max(abs(mer["E-Tot"]), 1e-30),
    }
    print(f"\n[MERRILL 2.2.1 Match - 3D Vortex] {name}:")
    print(f"  E_exch : ours={ours['exchange']:.12e} vs MERRILL={mer['E-Exch']:.12e} (rel={rel['exch']:.2e})")
    print(f"  E_demag: ours={ours['demag']:.12e} vs MERRILL={mer['E-Demag']:.12e} (rel={rel['demag']:.2e})")
    print(f"  E_anis : ours={ours['anisotropy']:.12e} vs MERRILL={mer['E-Anis']:.12e} (rel={rel['anis']:.2e})")
    print(f"  E_tot  : ours={ours['total']:.12e} vs MERRILL={mer['E-Tot']:.12e} (rel={rel['tot']:.2e})")
    kT = KB * mat_base["T_K"]
    dE_kT = abs(ours["total"] - mer["E-Tot"]) / kT
    print(f"  |dE_tot| = {dE_kT:.2e} kT at T = {mat_base['T_K']:.2f} K  (E_tot = {mer['E-Tot'] / kT:.1f} kT; "
          f"MERRILL Ms={mat_merrill['Ms']:.6e}, A={mat_merrill['A']:.6e}, K1={mat_merrill['K1']:.6e}, K2={mat_merrill['K2']:.6e})")

    # MERRILL prints ES16.8 (9 sig figs) and uses H2Lib + CG (~1e-8..1e-6)
    assert rel["exch"] < 1e-7
    assert rel["anis"] < 1e-7
    assert rel["demag"] < 1e-5
    assert rel["tot"] < 1e-5
    assert dE_kT < 1e-2, f"Absolute total-energy mismatch {dE_kT:.3e} kT exceeds 0.01 kT"


@requires_merrill
def test_merrill_cross_check():
    assert MERRILL_EXE.exists(), f"MERRILL executable not found at {MERRILL_EXE}"
    cases = [
        ("to_100nm (Magnetite 20C)", TO100_PAT, "Material: Type=Magnetite, TempC=20", magnetite(20.0)),
        ("V120 (Natural CT, Magnetite 20C)", V120_PAT, "Material: Type=Magnetite, TempC=20", magnetite(20.0)),
        ("to_100nm (Iron 590C)", TO100_PAT, "Material: Type=Iron, TempC=590", iron(590.0)),
        ("V120 (Natural CT, Iron 590C)", V120_PAT, "Material: Type=Iron, TempC=590", iron(590.0)),
    ]
    for name, pat, cmd, base in cases:
        assert pat.exists(), f"Mesh not found: {pat}"
        _compare_case(name, pat, cmd, base)


if __name__ == "__main__":
    test_merrill_cross_check()
    print("\nALL MERRILL 2.2.1 CROSS-CHECK TESTS PASSED!")
