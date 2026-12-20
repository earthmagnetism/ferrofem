"""FerroFEM energy, relaxation and CI-GNEB interface for symbarrier."""
from __future__ import annotations

import numpy as np
from .mesh import TetMesh
from .gpu import make_model
from .model import FerroFEM, normalize


class FerroFEMBackend:
    """Drop-in backend adapter exposing energy, relaxation, and geodesic CI-GNEB on FerroFEM."""

    def __init__(self, mesh: TetMesh, material: dict, device: str = "auto", bem_cache: str | None = None,
                 *, use_demag: bool = True):
        self.mesh = mesh
        self.material = dict(material)
        self.model: FerroFEM = make_model(mesh, material, device=device, bem_cache=bem_cache, use_demag=use_demag)
        self.coords = mesh.coords
        self.kT = self.model.kT

    def energy_kT(self, m: np.ndarray) -> float:
        return self.model.eg(normalize(m), in_kT=True)[0]

    def relax(self, m: np.ndarray, tol: float = 1e-4, maxit: int = 10000) -> tuple[np.ndarray, float]:
        m_out, E_kT, _, _ = self.model.relax(m, tol=tol, maxit=maxit, in_kT=True)
        return m_out, E_kT

    def gneb(
        self,
        m_start: np.ndarray,
        m_end: np.ndarray,
        n_images: int = 13,
        k_spring: float = 50.0,
        max_iter: int = 1000,
        tol_f: float = 5e-2,
        ci_gate: float = 5.0,
        dt_max: float = 2e-2,
        init_band: list[np.ndarray] | None = None,
    ) -> dict:
        """Geodesic CI-GNEB with FIRE optimizer in k_B T units on (S^2)^N.

        Antipodal spins have no unique shortest arc. The default arc goes
        through the least aligned Cartesian direction projected onto the
        tangent plane. Supply init_band to select a physical path explicitly.
        """
        n_nodes = self.mesh.n_nodes
        if max_iter < 1 or min(tol_f, ci_gate, dt_max) <= 0:
            raise ValueError("Positive iteration budget, tolerances and step size required")

        def unit(x):
            x = np.asarray(x, dtype=float)
            if (x.shape != (n_nodes, 3) or not np.isfinite(x).all()
                    or np.any(np.linalg.norm(x, axis=1) == 0)):
                raise ValueError("Expected finite, nonzero spins at every node")
            return normalize(x)

        a, b = unit(m_start), unit(m_end)
        if init_band is not None:
            band = [unit(img) for img in init_band]
            n_images = len(band)
            if n_images >= 3 and not (np.allclose(band[0], a) and np.allclose(band[-1], b)):
                raise ValueError("Initial band must include the prescribed endpoints")
        else:
            dot = np.clip(np.sum(a * b, axis=1, keepdims=True), -1., 1.)
            tangent = b - dot * a
            length = np.linalg.norm(tangent, axis=1, keepdims=True)
            theta = np.arctan2(length, dot)
            special = length[:, 0] < 1e-12
            u = a[special]
            ref = np.eye(3)[np.argmin(abs(u), axis=1)]
            tangent[special] = ref - (ref * u).sum(axis=1, keepdims=True) * u
            tangent = normalize(tangent)
            band = [normalize(np.cos(s * theta) * a + np.sin(s * theta) * tangent)
                    for s in np.linspace(0., 1., n_images)]
        if n_images < 3:
            raise ValueError("At least three images are required")
        band[0], band[-1] = a, b

        def rms_geo(x: np.ndarray, y: np.ndarray) -> float:
            ang = np.arccos(np.clip(np.sum(x * y, axis=1), -1.0 + 1e-12, 1.0 - 1e-12))
            return float(np.sqrt(np.mean(ang * ang)))

        vel = [np.zeros_like(b) for b in band]
        dt = min(5e-3, dt_max)
        alpha = 0.15
        n_pos = 0
        ci = False
        conv = False

        for it in range(1, max_iter + 1):
            Es, gs = [], []
            for b in band:
                e_i, g_i = self.model.eg(b, in_kT=True)
                if not np.isfinite(e_i) or not np.isfinite(g_i).all():
                    raise FloatingPointError("Nonfinite band energy or gradient")
                Es.append(e_i)
                gs.append(-g_i)  # force = -grad E
            i_max = max(range(1, n_images - 1), key=lambda i: Es[i])
            d = [rms_geo(band[i], band[i + 1]) for i in range(n_images - 1)]
            F = [None] * n_images
            fmax = 0.0
            for i in range(1, n_images - 1):
                m = band[i]
                if Es[i + 1] > Es[i] > Es[i - 1]:
                    tau = band[i + 1] - m
                elif Es[i - 1] > Es[i] > Es[i + 1]:
                    tau = m - band[i - 1]
                else:
                    dmax = max(abs(Es[i + 1] - Es[i]), abs(Es[i - 1] - Es[i]))
                    dmin = min(abs(Es[i + 1] - Es[i]), abs(Es[i - 1] - Es[i]))
                    tp, tm = band[i + 1] - m, m - band[i - 1]
                    tau = tp * dmax + tm * dmin if Es[i + 1] > Es[i - 1] else tp * dmin + tm * dmax
                tau = tau - np.sum(tau * m, axis=1, keepdims=True) * m
                tau = tau / (np.linalg.norm(tau) + 1e-30)
                f = gs[i] - np.sum(gs[i] * m, axis=1, keepdims=True) * m
                fpar = float(np.sum(f * tau)) * tau
                if ci and i == i_max:
                    ft = f - 2.0 * fpar
                else:
                    ft = f - fpar + k_spring * (d[i] - d[i - 1]) * (np.sqrt(n_nodes) * tau)
                F[i] = ft
                fmax = max(fmax, float(np.linalg.norm(ft)))

            # Test convergence only with the climbing force actually evaluated.
            # On exhaustion return exactly the band whose energies were measured.
            if ci and fmax < tol_f:
                conv = True
                break
            if it == max_iter:
                break
            if not ci and (it > 20 or fmax < tol_f) and fmax < ci_gate:
                ci = True
                for v in vel:
                    v.fill(0.0)
                continue

            P = sum(float(np.sum(F[i] * vel[i])) for i in range(1, n_images - 1))
            if P > 0.0:
                vn = np.sqrt(sum(float(np.sum(vel[i] ** 2)) for i in range(1, n_images - 1)))
                fn = np.sqrt(sum(float(np.sum(F[i] ** 2)) for i in range(1, n_images - 1))) + 1e-30
                for i in range(1, n_images - 1):
                    vel[i] = (1.0 - alpha) * vel[i] + alpha * (vn / fn) * F[i]
                n_pos += 1
                if n_pos > 5:
                    dt = min(dt * 1.05, dt_max)
                    alpha *= 0.99
            else:
                for i in range(1, n_images - 1):
                    vel[i].fill(0.0)
                dt = max(dt * 0.5, 1e-4)
                alpha = 0.15
                n_pos = 0

            for i in range(1, n_images - 1):
                vel[i] = vel[i] + dt * F[i]
                step = dt * vel[i]
                sn = np.linalg.norm(step, axis=1, keepdims=True)
                step = np.where(sn > 0.08, step * (0.08 / np.maximum(sn, 1e-30)), step)
                band[i] = normalize(band[i] + step)

        return {
            "band": band,
            "energies_kT": Es,
            "barrier_kT": max(Es) - Es[0],
            "i_max": i_max,
            "converged": conv,
            "iters": it,
            "fmax": fmax,
        }
