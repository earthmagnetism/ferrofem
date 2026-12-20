"""Verification tests for ferrofem.viz (differential diagnostics, ParaView .vtu/.pvd, interactive Three.js .html)."""
from __future__ import annotations

import json
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ferrofem import (
    make_cube_mesh,
    normalize,
    compute_field_diagnostics,
    extract_vortex_core,
    compute_imaging_maps,
    trace_magnetization_streamlines,
    trace_stray_field_lines,
    export_vtu,
    export_vtu_series,
    export_html,
)


def _vortex_state(mesh, polarity: float = 1.0) -> np.ndarray:
    c = mesh.coords - mesh.coords.mean(axis=0, keepdims=True)
    r = np.hypot(c[:, 0], c[:, 1])
    rc = 8e-9
    mz = polarity * np.exp(-(r / rc) ** 2)
    mxy = np.sqrt(np.maximum(0.0, 1.0 - mz ** 2))
    phi = np.arctan2(c[:, 1], c[:, 0]) + 0.5 * np.pi
    m = np.column_stack([mxy * np.cos(phi), mxy * np.sin(phi), mz])
    return normalize(m)


def test_linear_field_diagnostics_exact():
    """For a linear vector field m(x) = A x + b, P1 div, curl, and |grad m|^2 must be machine-exact."""
    mesh = make_cube_mesh(40e-9, 3)
    c = mesh.coords
    # Linear field: m_x = 2e7 x - 3e7 y, m_y = 5e7 x + 4e7 z, m_z = -1e7 x + 6e7 y + 7e7 z
    A = np.array([
        [2e7, -3e7, 0.0],
        [5e7, 0.0, 4e7],
        [-1e7, 6e7, 7e7],
    ], dtype=np.float64)
    m_lin = c @ A.T
    diag = compute_field_diagnostics(mesh, m_lin)

    exact_div = np.trace(A)  # 9e7
    exact_curl = np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])  # [2e7, 1e7, 8e7]
    exact_gsq = float(np.sum(A * A))

    err_div = float(np.max(np.abs(diag["div_m"] - exact_div))) / abs(exact_div)
    err_chg = float(np.max(np.abs(diag["vol_charge"] + exact_div))) / abs(exact_div)
    err_curl = float(np.max(np.abs(diag["curl_m"] - exact_curl[None, :]))) / np.linalg.norm(exact_curl)
    err_gsq = float(np.max(np.abs(diag["grad_sq"] - exact_gsq))) / exact_gsq

    print(f"Linear diagnostics exactness: div={err_div:.2e}, chg={err_chg:.2e}, curl={err_curl:.2e}, |grad m|^2={err_gsq:.2e}")
    assert err_div < 1e-13
    assert err_chg < 1e-13
    assert err_curl < 1e-13
    assert err_gsq < 1e-13


def test_viz_exports():
    mesh = make_cube_mesh(60e-9, 4)
    m0 = _vortex_state(mesh, polarity=1.0)
    m1 = _vortex_state(mesh, polarity=0.0)
    m2 = _vortex_state(mesh, polarity=-1.0)

    # Physical sign check: +z vs -z vortex core flips mean helicity sign!
    d_pos = compute_field_diagnostics(mesh, m0)
    d_neg = compute_field_diagnostics(mesh, m2)
    h_pos = float(np.sum(mesh.node_vols * d_pos["helicity"]) / mesh.total_volume)
    h_neg = float(np.sum(mesh.node_vols * d_neg["helicity"]) / mesh.total_volume)
    print(f"Vortex helicity sign check: +core={h_pos*1e-9:+.4f} nm^-1, -core={h_neg*1e-9:+.4f} nm^-1")
    assert h_pos > 0.0 and h_neg < 0.0
    assert abs(h_pos + h_neg) / abs(h_pos) < 1e-12
    assert float(np.max(d_pos["topo_density"])) > 0.0

    # Curved vortex with a Bloch point polarity flip at z = 0
    c = mesh.coords - mesh.coords.mean(axis=0, keepdims=True)
    xc = 6e-9 * np.sin(np.pi * c[:, 2] / 60e-9)
    yc = 4e-9 * np.cos(np.pi * c[:, 2] / 60e-9)
    dx, dy = c[:, 0] - xc, c[:, 1] - yc
    r = np.hypot(dx, dy)
    pol_z = np.tanh(c[:, 2] / 6e-9)
    mz_bp = pol_z * np.exp(-(r / 9e-9) ** 2)
    mxy_bp = np.sqrt(np.maximum(0.0, 1.0 - mz_bp ** 2))
    phi_bp = np.arctan2(dy, dx) + 0.5 * np.pi
    m_bp = normalize(np.column_stack([mxy_bp * np.cos(phi_bp), mxy_bp * np.sin(phi_bp), mz_bp]))

    core = extract_vortex_core(mesh, m_bp, n_slices=16)
    assert len(core["points"]) >= 10
    assert len(core["bloch_points"]) == 1, f"Expected 1 Bloch point, got {len(core['bloch_points'])}"
    bp_z_err = abs(float(core["bloch_points"][0, 2] - mesh.coords[:, 2].mean()))
    print(f"Vortex core & Bloch point check PASS (pts={len(core['points'])}, bp_z_err={bp_z_err*1e9:.2f} nm)")
    assert bp_z_err < 5e-9

    m_sls = trace_magnetization_streamlines(mesh, m0, n_seeds=8, n_steps=30)
    assert len(m_sls) >= 4
    h_sls = trace_stray_field_lines(mesh, m0, n_seeds=8, n_steps=30)
    assert len(h_sls) >= 4
    img = compute_imaging_maps(mesh, m_bp, grid_n=24)
    assert img["mfm_dHz_dz"].shape == (24, 24)
    assert img["holo_phase"].shape == (24, 24)
    assert float(np.max(np.abs(img["mfm_dHz_dz"]))) > 0.0
    assert float(np.max(np.abs(img["holo_phase"]))) > 0.0
    print(f"Field line & synthetic imaging PASS (M-streamlines={len(m_sls)}, H-stray={len(h_sls)}, MFM+Holo=24x24)")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # 1. Single .vtu export + XML schema & diagnostic field verification
        vtu_path = export_vtu(
            mesh,
            m0,
            tmp_p / "vortex.vtu",
            scalars={"u_demag": np.linspace(-1.0, 1.0, mesh.n_nodes)},
            vectors={"B_eff": 0.1 * m0},
            scale=1e9,
        )
        root = ET.parse(vtu_path).getroot()
        assert root.tag == "VTKFile" and root.attrib["type"] == "UnstructuredGrid"
        piece = root.find("./UnstructuredGrid/Piece")
        assert int(piece.attrib["NumberOfPoints"]) == mesh.n_nodes
        assert int(piece.attrib["NumberOfCells"]) == mesh.n_tets

        pt_arrays = {da.attrib["Name"]: da.text.split() for da in piece.findall("./PointData/DataArray")}
        expected_fields = {
            "m", "curl_m", "emergent_B", "B_eff",
            "mz", "phi_xy", "abs_mz", "div_m", "vol_charge",
            "curl_mag", "helicity", "grad_sq", "topo_density", "u_demag",
        }
        assert expected_fields.issubset(pt_arrays.keys())
        assert len(pt_arrays["curl_m"]) == 3 * mesh.n_nodes
        assert len(pt_arrays["emergent_B"]) == 3 * mesh.n_nodes
        assert len(pt_arrays["div_m"]) == mesh.n_nodes
        assert len(pt_arrays["helicity"]) == mesh.n_nodes
        print(f"VTU export check PASS ({vtu_path.stat().st_size} bytes, {len(pt_arrays)} fields)")

        # 2. Multi-frame .pvd + .vtu series export
        pvd_path = export_vtu_series(mesh, [m0, m1, m2], tmp_p / "series", prefix="neb", times=[0.0, 0.5, 1.0])
        pvd_root = ET.parse(pvd_path).getroot()
        datasets = pvd_root.findall("./Collection/DataSet")
        assert len(datasets) == 3
        for ds in datasets:
            assert (tmp_p / "series" / ds.attrib["file"]).exists()
        print("PVD trajectory export check PASS (3 frames)")

        # 3. Interactive HTML export with embedded differential diagnostics
        html_single = export_html(mesh, m0, tmp_p / "single.html", title="Cube60 Vortex", theme="light", default_color="curl")
        html_multi = export_html(
            mesh,
            [m0, m1, m2],
            tmp_p / "path.html",
            title="Cube60 Reversal Path",
            frame_labels=["Min (+z)", "Saddle (90°)", "Min (-z)"],
            theme="dark",
            default_color="hsl",
        )

        for hp, exp_frames in ((html_single, 1), (html_multi, 3)):
            txt = hp.read_text(encoding="utf-8")
            assert "<!DOCTYPE html>" in txt
            assert "ACESFilmicToneMapping" in txt
            assert "VIRIDIS" in txt
            assert "iso-sl" in txt
            m_json = re.search(r'<script id="ferrofem-data" type="application/json">(.*?)</script>', txt)
            assert m_json is not None, "Embedded JSON payload missing"
            data = json.loads(m_json.group(1))
            assert data["n_nodes"] == mesh.n_nodes
            assert len(data["frames"]) == exp_frames
            assert len(data["stats"]) == exp_frames
            for key in ("curl", "helicity", "charge", "exchange", "topo"):
                assert len(data["diag"][key]) == exp_frames
                assert len(data["diag"][key][0]) == data["n_nodes"]
                assert data["caps"][key] > 0.0
            assert len(data["cores"]) == exp_frames
            assert len(data["m_streams"]) == exp_frames
            assert len(data["stray_lines"]) == exp_frames
            assert len(data["imaging"]) == exp_frames
            assert data["imaging"][0]["n"] == 36
            assert "drawS2Sphere" in txt and "drawImagingMaps" in txt
        print(f"HTML interactive viewer check PASS (single={html_single.stat().st_size} B, multi={html_multi.stat().st_size} B)")

    print("ALL VISUALIZATION & DIFFERENTIAL DIAGNOSTICS TESTS PASSED!")


if __name__ == "__main__":
    test_linear_field_diagnostics_exact()
    test_viz_exports()
