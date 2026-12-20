"""Core FerroFEM micromagnetic model: energy, gradient, exact Euclidean & Riemannian HVP, and BB relaxation."""
from __future__ import annotations

import numpy as np
from .mesh import TetMesh
from .fem import FEMOperators, assemble_fem, assemble_weighted_operators
from .demag import DemagSolver
from .materials import MU0, KB


def normalize(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def tangent_basis(m: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal tangent basis V of shape (N, 3, 2) with e1 x e2 = m."""
    m = normalize(m)
    # Pick reference vector least aligned with m
    ref = np.zeros_like(m)
    use_x = np.abs(m[:, 0]) < 0.9
    ref[use_x, 0] = 1.0
    ref[~use_x, 1] = 1.0
    e1 = np.cross(m, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(m, e1)  # e1 x e2 = e1 x (m x e1) = m (right-handed!)
    return np.stack([e1, e2], axis=-1)


def euler_to_rotation(phi1_deg: float, Phi_deg: float, phi2_deg: float) -> np.ndarray:
    """Convert Bunge ZXZ Euler angles (degrees) to a 3x3 rotation matrix R in SO(3)."""
    a, b, c = np.radians([phi1_deg, Phi_deg, phi2_deg])
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cc, sc = np.cos(c), np.sin(c)
    Rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cb, -sb], [0.0, sb, cb]])
    Rz2 = np.array([[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]])
    return Rz1 @ Rx @ Rz2


def _parse_crystal_rotation(mdict: dict) -> np.ndarray | None:
    c_axes = mdict.get("crystal_axes", mdict.get("crystal_R", None))
    euler = mdict.get("euler_deg", None)
    u_axis = mdict.get("uniaxial_axis", None)
    if c_axes is not None:
        R = np.asarray(c_axes, dtype=np.float64)
        assert R.shape == (3, 3), f"crystal_axes/crystal_R must be (3, 3), got {R.shape}"
        return R
    if euler is not None:
        return euler_to_rotation(*euler)
    if u_axis is not None:
        c = np.asarray(u_axis, dtype=np.float64)
        c = c / np.linalg.norm(c)
        ref = np.array([1.0, 0.0, 0.0]) if abs(c[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        a = np.cross(ref, c); a /= np.linalg.norm(a)
        b = np.cross(c, a)
        return np.column_stack([a, b, c])
    return None


def stress_tensor_from_voigt(sigma_voigt: np.ndarray, lam100: float, lam111: float | None = None) -> np.ndarray:
    """Build nodal symmetric 3x3 magnetoelastic tensor S_i (J/m^3) from Voigt stress [sxx, syy, szz, syz, sxz, sxy].

    E_me = sum_i V_i * m_i^T S_i m_i. If lam111 is None, uses isotropic magnetostriction lam111 = lam100 = lam_s.
    """
    if lam111 is None:
        lam111 = lam100
    sv = np.asarray(sigma_voigt, dtype=np.float64)
    if sv.ndim == 1:
        sv = sv[None, :]
    n = sv.shape[0]
    S = np.zeros((n, 3, 3), dtype=np.float64)
    c1 = -1.5 * float(lam100)
    c2 = -1.5 * float(lam111)
    S[:, 0, 0] = c1 * sv[:, 0]
    S[:, 1, 1] = c1 * sv[:, 1]
    S[:, 2, 2] = c1 * sv[:, 2]
    S[:, 1, 2] = S[:, 2, 1] = c2 * sv[:, 3]
    S[:, 0, 2] = S[:, 2, 0] = c2 * sv[:, 4]
    S[:, 0, 1] = S[:, 1, 0] = c2 * sv[:, 5]
    return S


def uniaxial_stress_tensor(n_nodes: int, sigma_Pa: float, axis: np.ndarray | tuple, lam_s: float) -> np.ndarray:
    """Build uniform uniaxial stress tensor S (n_nodes, 3, 3) for E_me = -(3/2) lam_s sigma V (m . u)^2."""
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    sv = sigma_Pa * np.array([u[0]*u[0], u[1]*u[1], u[2]*u[2], u[1]*u[2], u[0]*u[2], u[0]*u[1]], dtype=np.float64)
    return np.broadcast_to(stress_tensor_from_voigt(sv, lam_s, lam_s), (n_nodes, 3, 3)).copy()


class FerroFEM:
    """Single-grain P1 tetrahedral FEM/BEM micromagnetic model.

    Energies are computed in Joules (J) by default; divide by self.kT for k_B T units.
    """

    def __init__(
        self,
        mesh: TetMesh,
        material: dict,
        bem_cache: str | None = None,
        use_demag: bool = True,
        symmetrize_demag: bool = True,
        B_ext: np.ndarray | tuple[float, float, float] | None = None,
        stress_tensor: np.ndarray | None = None,
        materials_by_subdomain: dict[int, dict] | None = None,
        demag_backend: str = "auto",
    ):
        self.mesh = mesh
        self.mat = dict(material)
        self.Ms = float(material["Ms"])
        self.A = float(material["A"])
        self.K1 = float(material["K1"])
        self.K2 = float(material.get("K2", 0.0))
        self.Ku = float(material.get("Ku", 0.0))        # optional uniaxial anisotropy: -Ku m_z^2
        self.Ku2 = float(material.get("Ku2", 0.0))      # optional orthorhombic term: +Ku2 m_y^2 (biaxial tests)
        self.Ku1_uni = float(material.get("Ku1_uni", 0.0))  # general uniaxial: Ku1_uni * sin^2(theta)
        self.Ku2_uni = float(material.get("Ku2_uni", 0.0))  # 4th-order uniaxial: Ku2_uni * sin^4(theta)
        self.K3_hex = float(material.get("K3_hex", 0.0))    # hexagonal basal 6-fold: K3_hex * sin^6(theta) * cos(6 phi)
        self.D_bulk = float(material.get("D_bulk", 0.0))  # bulk DMI: D_bulk int m . (curl m) dV (J/m^2)
        self.D_int = float(material.get("D_int", 0.0))    # interfacial DMI (normal z): D_int int [mz div(m) - (m.grad)mz] dV
        self.alpha = float(material.get("alpha", 0.01))

        # Optional crystal orientation matrix R in SO(3) (columns = crystal axes a, b, c in mesh frame)
        self.R_cryst: np.ndarray | None = _parse_crystal_rotation(material)
        self.T_K = float(material.get("T_K", 300.0))
        self.kT = KB * self.T_K
        self.use_demag = use_demag
        self.symmetrize_demag = symmetrize_demag

        self.fem: FEMOperators = assemble_fem(mesh)
        self.V = self.fem.V
        self.K = self.fem.K
        self.multiphase = materials_by_subdomain is not None
        self._anis_blocks: list[dict] = []

        if self.multiphase:
            sd = mesh.subdomains
            missing = set(np.unique(sd).tolist()) - {int(sid) for sid in materials_by_subdomain}
            if missing:
                raise ValueError(f"Missing material for mesh subdomains {sorted(missing)}")
            A_tet = np.empty(mesh.n_tets, dtype=np.float64)
            Ms_tet = np.empty(mesh.n_tets, dtype=np.float64)
            self.mu_node = np.zeros(mesh.n_nodes, dtype=np.float64)
            for sid, mdict in materials_by_subdomain.items():
                mask = sd == int(sid)
                A_tet[mask] = float(mdict["A"])
                Ms_tet[mask] = float(mdict["Ms"])
                V_sd = np.zeros(mesh.n_nodes, dtype=np.float64)
                tets_sd = mesh.tets[mask]
                vols_sd = mesh.vols[mask]
                for k in range(4):
                    np.add.at(V_sd, tets_sd[:, k], 0.25 * vols_sd)
                    np.add.at(self.mu_node, tets_sd[:, k], 0.25 * vols_sd * float(mdict["Ms"]))
                self._anis_blocks.append({
                    "V": V_sd,
                    "K1": float(mdict.get("K1", 0.0)),
                    "K2": float(mdict.get("K2", 0.0)),
                    "Ku": float(mdict.get("Ku", 0.0)),
                    "Ku2": float(mdict.get("Ku2", 0.0)),
                    "Ku1_uni": float(mdict.get("Ku1_uni", 0.0)),
                    "Ku2_uni": float(mdict.get("Ku2_uni", 0.0)),
                    "K3_hex": float(mdict.get("K3_hex", 0.0)),
                    "R": _parse_crystal_rotation(mdict),
                })
            self.K_ex, D_ms = assemble_weighted_operators(mesh, self.fem, A_tet, Ms_tet)
            self.demag: DemagSolver | None = (
                DemagSolver(mesh, self.fem, cache_path=bem_cache, D_ops=D_ms, demag_backend=demag_backend) if use_demag else None
            )
            self.c_demag = MU0  # Ms_tet is already embedded in D_ms
        else:
            self.K_ex = self.A * self.K
            self.demag = DemagSolver(mesh, self.fem, cache_path=bem_cache, demag_backend=demag_backend) if use_demag else None
            self.c_demag = MU0 * (self.Ms ** 2)
            self.mu_node = self.Ms * self.V
            self._anis_blocks.append({
                "V": self.V,
                "K1": self.K1,
                "K2": self.K2,
                "Ku": self.Ku,
                "Ku2": self.Ku2,
                "Ku1_uni": self.Ku1_uni,
                "Ku2_uni": self.Ku2_uni,
                "K3_hex": self.K3_hex,
                "R": self.R_cryst,
            })
        self.has_dmi = (self.D_bulk != 0.0) or (self.D_int != 0.0)
        if self.has_dmi:
            self.Wx = (self.fem.Dx.T - self.fem.Dx).tocsr()
            self.Wy = (self.fem.Dy.T - self.fem.Dy).tocsr()
            self.Wz = (self.fem.Dz.T - self.fem.Dz).tocsr()
        else:
            self.Wx = self.Wy = self.Wz = None

        self.B_ext: np.ndarray | None = None
        if B_ext is not None:
            self.set_field(B_ext)
        if stress_tensor is not None:
            st = np.asarray(stress_tensor, dtype=np.float64)
            if st.ndim == 2:
                st = np.broadcast_to(st[None, :, :], (mesh.n_nodes, 3, 3)).copy()
            self.S_stress = 0.5 * (st + np.swapaxes(st, -1, -2))
        else:
            self.S_stress = None

    def set_field(self, B_ext: np.ndarray | tuple[float, float, float] | None) -> None:
        """Set external magnetic field B_ext in Tesla (None, 3-vector, or (N, 3) nodal array)."""
        if B_ext is None:
            self.B_ext = None
            return
        arr = np.asarray(B_ext, dtype=np.float64)
        if arr.shape == (3,):
            self.B_ext = np.broadcast_to(arr[None, :], (self.mesh.n_nodes, 3)).copy()
        elif arr.shape == (self.mesh.n_nodes, 3):
            self.B_ext = arr.copy()
        else:
            raise ValueError(f"B_ext must have shape (3,) or ({self.mesh.n_nodes}, 3), got {arr.shape}")

    def _dmi_grad(self, m: np.ndarray) -> np.ndarray:
        """Exact Euclidean gradient (and HVP action) of bulk + interfacial DMI quadratic forms."""
        g = np.zeros_like(m)
        mx, my, mz = m[:, 0], m[:, 1], m[:, 2]
        if self.D_bulk != 0.0:
            g[:, 0] += self.D_bulk * (self.Wy @ mz - self.Wz @ my)
            g[:, 1] += self.D_bulk * (self.Wz @ mx - self.Wx @ mz)
            g[:, 2] += self.D_bulk * (self.Wx @ my - self.Wy @ mx)
        if self.D_int != 0.0:
            g[:, 0] += -self.D_int * (self.Wx @ mz)
            g[:, 1] += -self.D_int * (self.Wy @ mz)
            g[:, 2] += self.D_int * (self.Wx @ mx + self.Wy @ my)
        return g

    def _anis_eg(self, m: np.ndarray) -> tuple[float, np.ndarray]:
        """Compute total magnetocrystalline anisotropy (E_an, g_an) in Joules across all subdomains/crystal axes."""
        E_tot = 0.0
        g_tot = np.zeros_like(m)
        for blk in self._anis_blocks:
            V_b = blk["V"]
            R = blk["R"]
            mc = m @ R if R is not None else m
            x, y, z = mc[:, 0], mc[:, 1], mc[:, 2]
            x2, y2, z2 = x * x, y * y, z * z

            E_b = 0.0
            g_c = np.zeros_like(mc)
            if blk["K1"] != 0.0:
                w1 = blk["K1"] * V_b
                E_b += float(np.sum(w1 * (x2 * y2 + y2 * z2 + z2 * x2)))
                g_c += (2.0 * w1)[:, None] * np.column_stack([x * (y2 + z2), y * (z2 + x2), z * (x2 + y2)])
            if blk["K2"] != 0.0:
                w2 = blk["K2"] * V_b
                E_b += float(np.sum(w2 * (x2 * y2 * z2)))
                g_c += (2.0 * w2)[:, None] * np.column_stack([x * y2 * z2, y * z2 * x2, z * x2 * y2])
            if blk["Ku"] != 0.0:
                E_b += -blk["Ku"] * float(np.sum(V_b * z2))
                g_c[:, 2] += -2.0 * blk["Ku"] * V_b * z
            if blk["Ku2"] != 0.0:
                E_b += blk["Ku2"] * float(np.sum(V_b * y2))
                g_c[:, 1] += 2.0 * blk["Ku2"] * V_b * y
            if blk["Ku1_uni"] != 0.0 or blk["Ku2_uni"] != 0.0:
                s = 1.0 - z2
                E_b += float(np.sum(V_b * (blk["Ku1_uni"] * s + blk["Ku2_uni"] * s * s)))
                g_c[:, 2] += V_b * (-2.0 * z * (blk["Ku1_uni"] + 2.0 * blk["Ku2_uni"] * s))
            if blk["K3_hex"] != 0.0:
                x4, y4 = x2 * x2, y2 * y2
                w_hex = blk["K3_hex"] * V_b
                E_b += float(np.sum(w_hex * (x4 * x2 - 15.0 * x4 * y2 + 15.0 * x2 * y4 - y4 * y2)))
                g_c[:, 0] += w_hex * (6.0 * x4 * x - 60.0 * x2 * x * y2 + 30.0 * x * y4)
                g_c[:, 1] += w_hex * (-30.0 * x4 * y + 60.0 * x2 * y2 * y - 6.0 * y4 * y)

            E_tot += E_b
            g_tot += g_c @ R.T if R is not None else g_c
        return E_tot, g_tot

    def _anis_hvp(self, m: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Compute exact Euclidean Hessian of total magnetocrystalline anisotropy applied to v."""
        out_tot = np.zeros_like(v)
        for blk in self._anis_blocks:
            V_b = blk["V"]
            R = blk["R"]
            mc = m @ R if R is not None else m
            vc = v @ R if R is not None else v
            x, y, z = mc[:, 0], mc[:, 1], mc[:, 2]
            vx, vy, vz = vc[:, 0], vc[:, 1], vc[:, 2]
            x2, y2, z2 = x * x, y * y, z * z

            out_c = np.zeros_like(vc)
            if blk["K1"] != 0.0:
                w = blk["K1"] * V_b
                out_c[:, 0] += w * (2.0 * (y2 + z2) * vx + 4.0 * x * y * vy + 4.0 * x * z * vz)
                out_c[:, 1] += w * (4.0 * x * y * vx + 2.0 * (z2 + x2) * vy + 4.0 * y * z * vz)
                out_c[:, 2] += w * (4.0 * x * z * vx + 4.0 * y * z * vy + 2.0 * (x2 + y2) * vz)
            if blk["K2"] != 0.0:
                w2 = blk["K2"] * V_b
                out_c[:, 0] += w2 * (2.0 * y2 * z2 * vx + 4.0 * x * y * z2 * vy + 4.0 * x * y2 * z * vz)
                out_c[:, 1] += w2 * (4.0 * x * y * z2 * vx + 2.0 * z2 * x2 * vy + 4.0 * x2 * y * z * vz)
                out_c[:, 2] += w2 * (4.0 * x * y2 * z * vx + 4.0 * x2 * y * z * vy + 2.0 * x2 * y2 * vz)
            if blk["Ku"] != 0.0:
                out_c[:, 2] += -2.0 * blk["Ku"] * V_b * vz
            if blk["Ku2"] != 0.0:
                out_c[:, 1] += 2.0 * blk["Ku2"] * V_b * vy
            if blk["Ku1_uni"] != 0.0 or blk["Ku2_uni"] != 0.0:
                out_c[:, 2] += V_b * (-2.0 * blk["Ku1_uni"] - 4.0 * blk["Ku2_uni"] * (1.0 - 3.0 * z2)) * vz
            if blk["K3_hex"] != 0.0:
                x4, y4 = x2 * x2, y2 * y2
                w_hex = blk["K3_hex"] * V_b
                hxx = 30.0 * x4 - 180.0 * x2 * y2 + 30.0 * y4
                hxy = -120.0 * x2 * x * y + 120.0 * x * y2 * y
                out_c[:, 0] += w_hex * (hxx * vx + hxy * vy)
                out_c[:, 1] += w_hex * (hxy * vx - hxx * vy)

            out_tot += out_c @ R.T if R is not None else out_c
        return out_tot

    def energy_components(self, m: np.ndarray) -> dict[str, float]:
        """Return individual energy terms in Joules (exchange, demag, anisotropy, total)."""
        m = np.asarray(m, dtype=np.float64)
        Km = np.column_stack([self.K_ex @ m[:, 0], self.K_ex @ m[:, 1], self.K_ex @ m[:, 2]])
        E_ex = float(np.sum(m * Km))

        if self.use_demag and self.demag is not None:
            Am = self.demag.apply_forward(m)
            E_demag = 0.5 * self.c_demag * float(np.sum(m * Am))
        else:
            E_demag = 0.0

        E_an, _ = self._anis_eg(m)

        if self.B_ext is not None:
            E_zee = -float(np.sum(self.mu_node[:, None] * m * self.B_ext))
        else:
            E_zee = 0.0

        if self.S_stress is not None:
            E_stress = float(np.einsum("i,ia,iab,ib->", self.V, m, self.S_stress, m))
        else:
            E_stress = 0.0

        if self.has_dmi:
            E_dmi = 0.5 * float(np.sum(m * self._dmi_grad(m)))
        else:
            E_dmi = 0.0

        return {
            "exchange": E_ex,
            "demag": E_demag,
            "anisotropy": E_an,
            "zeeman": E_zee,
            "stress": E_stress,
            "dmi": E_dmi,
            "total": E_ex + E_demag + E_an + E_zee + E_stress + E_dmi,
        }

    def eg(self, m: np.ndarray, in_kT: bool = False) -> tuple[float, np.ndarray]:
        """Return (E, Euclidean gradient dE/dm) in Joules (or k_B T if in_kT=True)."""
        m = np.asarray(m, dtype=np.float64)
        Km = np.column_stack([self.K_ex @ m[:, 0], self.K_ex @ m[:, 1], self.K_ex @ m[:, 2]])
        E_ex = float(np.sum(m * Km))
        g = 2.0 * Km

        if self.use_demag and self.demag is not None:
            if self.symmetrize_demag:
                Am_sym = self.demag.apply_symmetric(m)
                E_demag = 0.5 * self.c_demag * float(np.sum(m * Am_sym))
                g = g + self.c_demag * Am_sym
            else:
                Am_fwd = self.demag.apply_forward(m)
                E_demag = 0.5 * self.c_demag * float(np.sum(m * Am_fwd))
                g = g + self.c_demag * Am_fwd
        else:
            E_demag = 0.0

        E_an, g_an = self._anis_eg(m)

        if self.B_ext is not None:
            g_zee = (-self.mu_node)[:, None] * self.B_ext
            E_zee = float(np.sum(m * g_zee))
        else:
            E_zee = 0.0
            g_zee = 0.0

        if self.S_stress is not None:
            Sm = np.einsum("iab,ib->ia", self.S_stress, m)
            E_stress = float(np.sum(self.V * np.sum(m * Sm, axis=1)))
            g_an = g_an + (2.0 * self.V)[:, None] * Sm
        else:
            E_stress = 0.0

        if self.has_dmi:
            g_dmi = self._dmi_grad(m)
            E_dmi = 0.5 * float(np.sum(m * g_dmi))
            g_an = g_an + g_dmi
        else:
            E_dmi = 0.0

        E = E_ex + E_demag + E_an + E_zee + E_stress + E_dmi
        g = g + g_an + g_zee
        if in_kT:
            return E / self.kT, g / self.kT
        return E, g

    def hess_euclid(self, m: np.ndarray, v: np.ndarray, in_kT: bool = False) -> np.ndarray:
        """Exact Euclidean Hessian of E at m applied to v (both shape (N, 3))."""
        m = np.asarray(m, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        Kv = np.column_stack([self.K_ex @ v[:, 0], self.K_ex @ v[:, 1], self.K_ex @ v[:, 2]])
        out = 2.0 * Kv

        if self.use_demag and self.demag is not None:
            if self.symmetrize_demag:
                out = out + self.c_demag * self.demag.apply_symmetric(v)
            else:
                out = out + self.c_demag * self.demag.apply_forward(v)

        out = out + self._anis_hvp(m, v)
        if self.S_stress is not None:
            out = out + (2.0 * self.V)[:, None] * np.einsum("iab,ib->ia", self.S_stress, v)
        if self.has_dmi:
            out = out + self._dmi_grad(v)

        return out / self.kT if in_kT else out

    def riemann_hvp(self, m: np.ndarray, V_tan: np.ndarray, x: np.ndarray, g_euclid: np.ndarray | None = None, in_kT: bool = False) -> np.ndarray:
        """Riemannian Hessian in tangent chart V_tan (N, 3, 2) applied to flat vector x (2N,)."""
        if g_euclid is None:
            _, g_euclid = self.eg(m, in_kT=in_kT)
        mg = np.sum(m * g_euclid, axis=1)
        f = np.einsum("nak,nk->na", V_tan, x.reshape(-1, 2))
        hf = self.hess_euclid(m, f, in_kT=in_kT)
        return np.einsum("nak,na->nk", V_tan, hf).ravel() - np.repeat(mg, 2) * x

    def _local_anis_hess_3x3(self, m: np.ndarray) -> np.ndarray:
        """Build node-wise (N, 3, 3) exact anisotropy Hessian tensor in 3 vectorized passes."""
        N = self.mesh.n_nodes
        H_loc = np.zeros((N, 3, 3), dtype=np.float64)
        for a in range(3):
            ea = np.zeros((N, 3), dtype=np.float64)
            ea[:, a] = 1.0
            H_loc[:, :, a] = self._anis_hvp(m, ea)
        return H_loc

    def hess_euclid_batch(
        self,
        m: np.ndarray,
        V_batch: np.ndarray,
        in_kT: bool = False,
        H_anis_loc: np.ndarray | None = None,
    ) -> np.ndarray:
        """Batched multi-RHS exact Euclidean Hessian on V_batch of shape (N, 3, K) -> (N, 3, K)."""
        V_batch = np.asarray(V_batch, dtype=np.float64)
        out = 2.0 * np.stack(
            [self.K_ex @ V_batch[:, 0, :], self.K_ex @ V_batch[:, 1, :], self.K_ex @ V_batch[:, 2, :]],
            axis=1,
        )

        if self.use_demag and self.demag is not None:
            if self.symmetrize_demag:
                out = out + self.c_demag * self.demag.apply_symmetric_batch(V_batch)
            else:
                out = out + self.c_demag * self.demag.apply_forward_batch(V_batch)

        if H_anis_loc is None:
            H_anis_loc = self._local_anis_hess_3x3(m)
        out = out + np.einsum("iab,ibk->iak", H_anis_loc, V_batch)

        if self.S_stress is not None:
            out = out + (2.0 * self.V)[:, None, None] * np.einsum("iab,ibk->iak", self.S_stress, V_batch)
        if self.has_dmi:
            out = out + self._dmi_grad(V_batch)

        return out / self.kT if in_kT else out

    def riemann_hvp_batch(
        self,
        m: np.ndarray,
        V_tan: np.ndarray,
        X_batch: np.ndarray,
        g_euclid: np.ndarray | None = None,
        in_kT: bool = False,
        H_anis_loc: np.ndarray | None = None,
    ) -> np.ndarray:
        """Batched Riemannian Hessian in tangent chart V_tan (N, 3, 2) applied to X_batch (2N, K) -> (2N, K)."""
        if g_euclid is None:
            _, g_euclid = self.eg(m, in_kT=in_kT)
        N = self.mesh.n_nodes
        K = X_batch.shape[1]
        mg = np.sum(m * g_euclid, axis=1)
        F = np.einsum("nac,nck->nak", V_tan, X_batch.reshape(N, 2, K))
        HF = self.hess_euclid_batch(m, F, in_kT=in_kT, H_anis_loc=H_anis_loc)
        out = np.einsum("nac,nak->nck", V_tan, HF).reshape(2 * N, K)
        return out - np.repeat(mg, 2)[:, None] * X_batch

    def relax(self, m: np.ndarray, tol: float = 1e-4, maxit: int = 10000, in_kT: bool = True) -> tuple[np.ndarray, float, float, int]:
        """Riemannian Barzilai-Borwein descent on (S^2)^N."""
        m = normalize(np.asarray(m, dtype=np.float64))
        E, g = self.eg(m, in_kT=in_kT)
        gt = g - np.sum(g * m, axis=1, keepdims=True) * m
        a = 1e-3
        it = 0
        while it < maxit:
            gn = float(np.linalg.norm(gt))
            if gn < tol:
                break
            while True:
                mn = normalize(m - a * gt)
                En, gnw = self.eg(mn, in_kT=in_kT)
                if En <= E + 1e-12 * abs(E) or a < 1e-12:
                    break
                a *= 0.5
            gtn = gnw - np.sum(gnw * mn, axis=1, keepdims=True) * mn
            s = (mn - m).ravel()
            y = (gtn - gt).ravel()
            sy = float(s @ y)
            a = min(max(float(s @ s) / sy, 1e-6), 10.0) if sy > 0 else min(a * 2.0, 10.0)
            m, E, gt = mn, En, gtn
            it += 1
        return m, E, float(np.linalg.norm(gt)), it
