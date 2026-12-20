"""Self-contained checks for meshes, fields, Hessians and transition paths."""
from pathlib import Path
import tempfile
import numpy as np
import ferrofem as ff
from ferrofem.efollow import to_chart, to_field
from ferrofem.htst import llg_dynamical_action
from ferrofem.mesh import build_tet_mesh


def test_plate_geometry_and_pat_units():
    for shape, sides in (("disk", 24), ("hex", 6)):
        mesh = ff.make_disk_mesh(40e-9, 5e-9, n_rad=4, n_z=2, shape=shape)
        area = sides / 2 * (20e-9)**2 * np.sin(2*np.pi/sides)
        np.testing.assert_allclose(mesh.total_volume, area * 5e-9, rtol=1e-13)
        assert mesh.n_nodes == 183 and mesh.n_tets == 576 and mesh.vols.min() > 0
        assert np.linalg.norm(mesh.face_areas @ mesh.face_normals) < 1e-13 * area
    with tempfile.TemporaryDirectory() as folder:
        pat = Path(folder) / "unit.pat"
        pat.write_text("1 1 0 1\n0 0 0\n1 2 0 1\n1 0 0\n1 3 0 1\n0 1 0\n"
                       "1 4 0 1\n0 0 1\n2 1 5 2\n4 0 7\n1 2 3 4\n99\n")
        m = ff.read_pat(pat)
        assert isinstance(m, ff.TetMesh) and m.n_faces == 4 and m.subdomains.tolist() == [7]
        np.testing.assert_allclose(m.total_volume, 1e-18/6, rtol=1e-13)
        with np.testing.assert_raises(ValueError):
            ff.FerroFEM(m, ff.iron(20.), materials_by_subdomain={1: ff.iron(20.)})


def test_bem_cache_is_geometry_specific():
    a = ff.make_cube_mesh(12e-9, 2)
    b = build_tet_mesh(a.coords * [1., 1., 1.4], a.tets)
    with tempfile.TemporaryDirectory() as folder:
        cache = Path(folder) / "B.npz"
        B0 = ff.assemble_bem(a, cache)
        B1 = ff.assemble_bem(b, cache)
        assert np.max(abs(B0 - B1)) > 1e-3
        np.testing.assert_array_equal(B1, ff.assemble_bem(b))
        np.testing.assert_array_equal(B1, ff.assemble_bem(b, cache))


def test_batched_derivatives_and_dense_hessian():
    rng = np.random.default_rng(801)
    mesh = ff.make_cube_mesh(14e-9, 2)
    n = mesh.n_nodes
    mat = dict(ff.magnetite(20.), D_bulk=3e-4, D_int=2e-4, euler_deg=(5., 20., 15.))
    model = ff.FerroFEM(mesh, mat, stress_tensor=ff.uniaxial_stress_tensor(n, 3e7, (1, 2, 1), 3e-5))
    assert isinstance(model.fem, ff.FEMOperators)
    m = ff.normalize(rng.normal(size=(n, 3)))
    v = rng.normal(size=(n, 3, 3))
    for key in ("apply_forward", "apply_adjoint", "apply_symmetric"):
        single = getattr(model.demag, key)
        batched = getattr(model.demag, key + "_batch")
        ref = np.stack([single(col) for col in v.transpose(2, 0, 1)], axis=-1)
        assert np.linalg.norm(ref - batched(v)) < 1e-12 * np.linalg.norm(ref)
    h = model.hess_euclid_batch(m, v, in_kT=True)
    H, basis = ff.assemble_dense_riemann_hessian(model, m, in_kT=True)
    x = rng.normal(size=(2*n, 3))
    hx = model.riemann_hvp_batch(m, basis, x, in_kT=True)
    for i in range(3):
        np.testing.assert_allclose(h[:, :, i], model.hess_euclid(m, v[:, :, i], in_kT=True), atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(hx[:, i], model.riemann_hvp(m, basis, x[:, i], in_kT=True), atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(hx, H @ x, atol=1e-11, rtol=1e-11)


def _biaxial():
    # Equal lumped volumes keep the coherent mode invariant along the whole band.
    mesh = build_tet_mesh(6e-9*np.vstack((np.zeros(3), np.eye(3))), [[0, 1, 2, 3]])
    mat = dict(Ms=4.8e5, A=1.33e-11, K1=0., Ku=2e4, Ku2=5e4, T_K=300.)
    z = np.tile([0., 0., 1.], (mesh.n_nodes, 1))
    return mesh, mat, z, z[:, ::-1].copy()


def test_antipodal_gneb_barrier_and_stopping():
    mesh, mat, z, x = _biaxial()
    be = ff.FerroFEMBackend(mesh, mat, device="cpu", use_demag=False)
    exact = mat["Ku"] * mesh.total_volume / be.kT
    path = be.gneb(z, -z, n_images=7, max_iter=10, tol_f=1e-8)
    assert path["converged"] and path["i_max"] == 3 and path["iters"] >= 2
    np.testing.assert_allclose(path["barrier_kT"], exact, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(path["band"], axis=-1), 1., atol=1e-14)
    np.testing.assert_allclose(path["band"][3], x, atol=1e-14)
    # A displaced highest image needs an actual climbing step to reach the saddle.
    band = [z, ff.normalize(x + .15*z), -z]
    short = be.gneb(z, -z, init_band=band, max_iter=3, tol_f=1e-9)
    assert not short["converged"]
    np.testing.assert_allclose(short["energies_kT"], [be.energy_kT(m) for m in short["band"]], atol=1e-12)
    relaxed = be.gneb(z, -z, init_band=band, max_iter=2000, tol_f=1e-6)
    assert relaxed["converged"] and relaxed["fmax"] < 1e-6
    np.testing.assert_allclose(relaxed["barrier_kT"], exact, rtol=1e-8)
    with np.testing.assert_raises(ValueError):
        be.gneb(z, z*0)
    print(f"CI-GNEB Ku V/kT = {exact:.12g}, displaced band = {relaxed['barrier_kT']:.12g}")


def test_multi_alpha_and_linearized_llg():
    mesh, mat, z, x = _biaxial()
    model = ff.FerroFEM(mesh, mat, use_demag=False)
    alphas = (.01, .1, .5)
    results, ev = ff.compute_htst_multi_alpha(model, z, x, alphas)
    cached, _ = ff.compute_htst_multi_alpha(model, z, x, alphas, ev_min=ev)
    for alpha in alphas:
        ref = ff.compute_htst(model, z, x, alpha=alpha)
        assert isinstance(ref, ff.HTSTResult)
        for res in (results[alpha], cached[alpha]):
            np.testing.assert_allclose([res.lambda_plus, res.f0_Hz, res.tau0_s],
                                       [ref.lambda_plus, ref.f0_Hz, ref.tau0_s], rtol=1e-10)
    basis = ff.tangent_basis(x)
    _, g = model.eg(x)
    lin = llg_dynamical_action(model, x, basis, g, .1)
    u = np.random.default_rng(8).normal(size=2*mesh.n_nodes)
    v = to_field(basis, u)
    def rate(eps):
        return to_chart(basis, ff.llg_rhs(model, ff.normalize(x + eps*v), .1)[1])
    fd = (rate(1e-6) - rate(-1e-6)) / 2e-6
    assert np.linalg.norm(lin @ u - fd) < 1e-8 * np.linalg.norm(fd)


def test_field_units_and_rotations():
    mesh, mat, z, x = _biaxial()
    assert abs(ff.KB / 1.380649e-23 - 1) < 1e-12 and abs(ff.MU0/(4e-7*np.pi) - 1) < 1e-9
    assert abs(ff.GAMMA_E/1.76086e11 - 1) < 1e-5
    np.testing.assert_allclose(ff.euler_to_rotation(90, 0, 0) @ [1, 0, 0], [0, 1, 0], atol=1e-14)
    model = ff.FerroFEM(mesh, dict(mat, Ku=0.), use_demag=False)
    e, field = ff.effective_field_T(model, z, B_ext=.2*z)
    np.testing.assert_allclose(field, .2*z, atol=1e-12)
    np.testing.assert_allclose(e, -.2*mat["Ms"]*mesh.total_volume, rtol=1e-12)
    _, rate = ff.llg_rhs(model, x, 0., B_ext=.2*z)
    np.testing.assert_allclose(rate, ff.GAMMA_E*.2*np.cross(z, x), atol=1e-6)
    traj = ff.integrate_llg(model, x, dt=1e-14, n_steps=5, B_ext=lambda t: .2*z, record_every=2)
    assert isinstance(traj, ff.LLGTrajectory)
    np.testing.assert_allclose(traj.times_s, np.array([0, 2, 4, 5])*1e-14, atol=1e-25)


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("PASS", name)
