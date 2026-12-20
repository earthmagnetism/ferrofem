"""Landau-Lifshitz-Gilbert (LLG) time integrator on (S^2)^N for FerroFEM."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from .model import FerroFEM, normalize
from .materials import GAMMA_E, KB


@dataclass
class LLGTrajectory:
    times_s: np.ndarray       # (n_steps + 1,)
    energies_J: np.ndarray    # (n_steps + 1,)
    mean_m: np.ndarray        # (n_steps + 1, 3) volume-weighted <m>
    m_final: np.ndarray       # (N, 3)


def effective_field_T(
    model: FerroFEM,
    m: np.ndarray,
    B_ext: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Compute (E_total_J, B_eff_T) where B_eff_i = -(1 / (Ms * V_i)) * dE/dm_i + B_ext (in Tesla)."""
    E, g = model.eg(m, in_kT=False)
    mu = getattr(model, "mu_node", model.Ms * model.V)
    safe_mu = np.where(mu > 0.0, mu, 1.0)
    B_eff = np.where(mu[:, None] > 0.0, -g / safe_mu[:, None], 0.0)
    if B_ext is not None:
        B_ext_arr = np.asarray(B_ext, dtype=np.float64)
        if B_ext_arr.ndim == 1:
            B_ext_arr = B_ext_arr[None, :]
        B_eff = B_eff + B_ext_arr
        E = E - float(np.sum(mu[:, None] * m * B_ext_arr))
    return E, B_eff


def llg_rhs(
    model: FerroFEM,
    m: np.ndarray,
    alpha: float,
    B_ext: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Evaluate dm/dt = -(gamma_e / (1 + alpha^2)) * [m x B_eff + alpha * m x (m x B_eff)]."""
    E, B_eff = effective_field_T(model, m, B_ext=B_ext)
    m_cross_B = np.cross(m, B_eff)
    if alpha != 0.0:
        dmdt = (-GAMMA_E / (1.0 + alpha * alpha)) * (m_cross_B + alpha * np.cross(m, m_cross_B))
    else:
        dmdt = -GAMMA_E * m_cross_B
    return E, dmdt


def integrate_llg(
    model: FerroFEM,
    m0: np.ndarray,
    dt: float,
    n_steps: int,
    alpha: float | None = None,
    B_ext: np.ndarray | Callable[[float], np.ndarray] | None = None,
    record_every: int = 1,
) -> LLGTrajectory:
    """Integrate the damped LLG equation using 4th-order Runge-Kutta on (S^2)^N."""
    alpha = model.alpha if alpha is None else float(alpha)
    m = normalize(np.asarray(m0, dtype=np.float64))
    w_vol = model.V / float(model.V.sum())

    def get_B(t_val: float) -> np.ndarray | None:
        if B_ext is None:
            return None
        return B_ext(t_val) if callable(B_ext) else B_ext

    times = []
    energies = []
    mean_ms = []

    E0, _ = effective_field_T(model, m, B_ext=get_B(0.0))
    times.append(0.0)
    energies.append(E0)
    mean_ms.append(w_vol @ m)

    t = 0.0
    for step in range(1, n_steps + 1):
        _, k1 = llg_rhs(model, m, alpha, get_B(t))
        m1 = normalize(m + 0.5 * dt * k1)
        _, k2 = llg_rhs(model, m1, alpha, get_B(t + 0.5 * dt))
        m2 = normalize(m + 0.5 * dt * k2)
        _, k3 = llg_rhs(model, m2, alpha, get_B(t + 0.5 * dt))
        m3 = normalize(m + dt * k3)
        _, k4 = llg_rhs(model, m3, alpha, get_B(t + dt))
        m = normalize(m + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        t = step * dt

        if step % record_every == 0 or step == n_steps:
            E_now, _ = effective_field_T(model, m, B_ext=get_B(t))
            times.append(t)
            energies.append(E_now)
            mean_ms.append(w_vol @ m)

    return LLGTrajectory(
        times_s=np.array(times, dtype=np.float64),
        energies_J=np.array(energies, dtype=np.float64),
        mean_m=np.array(mean_ms, dtype=np.float64),
        m_final=m,
    )


def integrate_langevin_llg(
    model: FerroFEM,
    m0: np.ndarray,
    dt: float,
    n_steps: int,
    T_K: float | None = None,
    alpha: float | None = None,
    B_ext: np.ndarray | Callable[[float], np.ndarray] | None = None,
    record_every: int = 1,
    seed: int = 0,
) -> LLGTrajectory:
    """Stochastic thermal Langevin LLG integrator on (S^2)^N using Stratonovich Heun predictor-corrector.

    Thermal field standard deviation at node i (in Tesla):
        sigma_B,i = sqrt(2 * alpha * k_B * T / (gamma_e * mu_i * dt)),   mu_i = Ms_i * V_i.
    """
    alpha = model.alpha if alpha is None else float(alpha)
    T_K = model.T_K if T_K is None else float(T_K)
    m = normalize(np.asarray(m0, dtype=np.float64))
    mu = getattr(model, "mu_node", model.Ms * model.V)
    w_vol = mu / float(np.sum(mu))
    rng = np.random.default_rng(seed)

    if T_K > 0.0 and alpha > 0.0:
        safe_mu = np.where(mu > 0.0, mu, 1.0)
        sigma_B = np.where(mu > 0.0, np.sqrt((2.0 * alpha * KB * T_K) / (GAMMA_E * safe_mu * dt)), 0.0)[:, None]
    else:
        sigma_B = None

    def get_B(t_val: float) -> np.ndarray | None:
        if B_ext is None:
            return None
        return B_ext(t_val) if callable(B_ext) else B_ext

    def _rhs_with_noise(m_cur: np.ndarray, t_val: float, B_th: np.ndarray | None) -> np.ndarray:
        _, B_eff = effective_field_T(model, m_cur, B_ext=get_B(t_val))
        if B_th is not None:
            B_eff = B_eff + B_th
        m_cross_B = np.cross(m_cur, B_eff)
        if alpha != 0.0:
            return (-GAMMA_E / (1.0 + alpha * alpha)) * (m_cross_B + alpha * np.cross(m_cur, m_cross_B))
        return -GAMMA_E * m_cross_B

    times, energies, mean_ms = [], [], []
    E0, _ = effective_field_T(model, m, B_ext=get_B(0.0))
    times.append(0.0)
    energies.append(E0)
    mean_ms.append(w_vol @ m)

    t = 0.0
    for step in range(1, n_steps + 1):
        B_th = sigma_B * rng.normal(size=m.shape) if sigma_B is not None else None
        k1 = _rhs_with_noise(m, t, B_th)
        m_pred = normalize(m + dt * k1)
        k2 = _rhs_with_noise(m_pred, t + dt, B_th)
        m = normalize(m + 0.5 * dt * (k1 + k2))
        t = step * dt

        if step % record_every == 0 or step == n_steps:
            E_now, _ = effective_field_T(model, m, B_ext=get_B(t))
            times.append(t)
            energies.append(E_now)
            mean_ms.append(w_vol @ m)

    return LLGTrajectory(
        times_s=np.array(times, dtype=np.float64),
        energies_J=np.array(energies, dtype=np.float64),
        mean_m=np.array(mean_ms, dtype=np.float64),
        m_final=m,
    )
