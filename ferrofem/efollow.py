"""Matrix-free hybrid eigenvector following (Lanczos + Baker's P-RFO + CG) for FerroFEM."""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh, cg
from .model import FerroFEM, normalize, tangent_basis


def to_field(V_tan: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.einsum("nak,nk->na", V_tan, x.reshape(-1, 2))


def to_chart(V_tan: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.einsum("nak,na->nk", V_tan, f).ravel()


def chart_ops(model: FerroFEM, m: np.ndarray, in_kT: bool = True):
    m = normalize(m)
    V_tan = tangent_basis(m)
    E, g_e = model.eg(m, in_kT=in_kT)
    g = to_chart(V_tan, g_e)
    n2 = len(g)
    Hop = LinearOperator(
        (n2, n2),
        matvec=lambda x: model.riemann_hvp(m, V_tan, x, g_euclid=g_e, in_kT=in_kT),
        dtype=np.float64,
    )
    return m, V_tan, E, g, Hop


def lowest_modes(Hop: LinearOperator, k: int, v0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    lam, U = eigsh(Hop, k=k, which="SA", v0=v0, tol=1e-8, maxiter=5000)
    o = np.argsort(lam)
    return lam[o], U[:, o]


def _rfo_shift(lr: np.ndarray, Fr: np.ndarray) -> float:
    lo = float(min(lr.min(), 0.0) - np.sqrt((Fr ** 2).sum()) - 1.0)
    hi = float(min(lr.min(), 0.0) - 1e-12)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid - float((Fr ** 2 / (mid - lr)).sum()) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def follow(
    model: FerroFEM,
    m: np.ndarray,
    u3: np.ndarray,
    k: int = 6,
    R: float = 0.04,
    maxit: int = 120,
    gtol: float = 1e-4,
    E_max_kT: float | None = None,
    verbose: bool = False,
):
    """Climb from m along mode u3 (shape (N, 3)) to an index-1 saddle using Lanczos + Baker P-RFO + CG.

    If E_max_kT is given, stops early and returns converged=False whenever E > E_max_kT.
    Returns (m, E_kT, |g_tan|, lam_lowest, iters, converged).
    """
    n = len(m)
    v0 = None
    for it in range(maxit):
        m, V_tan, E, g, Hop = chart_ops(model, m, in_kT=True)
        u = to_chart(V_tan, u3)
        u /= np.linalg.norm(u)
        lam, U = lowest_modes(Hop, k, v0=u if v0 is None else to_chart(V_tan, v0))
        j = int(np.argmax(np.abs(U.T @ u)))
        gn = float(np.linalg.norm(g))
        nneg = int((lam < 0.0).sum())

        cl = [i for i in range(k) if abs(lam[i] - lam[j]) <= 0.05 * abs(lam[j]) + 1e-3]
        if len(cl) > 1:
            Uc = U[:, cl]
            w = Uc @ (Uc.T @ u)
            w /= np.linalg.norm(w)
            Q, _ = np.linalg.qr(np.column_stack([w] + [Uc[:, i] for i in range(len(cl))]))
            Q = Q[:, : len(cl)]
            Q[:, 0] *= np.sign(Q[:, 0] @ w)
            U = U.copy()
            U[:, cl] = Q
            lam = lam.copy()
            lam[cl] = lam[j]
            j = cl[0]

        if verbose and it % 5 == 0:
            print(f"  [efollow] it={it:3d} E={E:.3f} kT |g|={gn:.2e} nneg={nneg} j={j} lam_j={lam[j]:.4f}", flush=True)
        if E_max_kT is not None and E > float(E_max_kT):
            return m, E, gn, lam, it, False
        if gn < gtol and nneg == 1 and lam[j] < 0.0 and lam[1] > 0.0:
            return m, E, gn, lam, it, True

        F = U.T @ g
        h = np.zeros(k, dtype=np.float64)
        mup = 0.5 * lam[j] + np.sqrt(0.25 * lam[j] ** 2 + F[j] ** 2)
        den = lam[j] - mup
        h[j] = -F[j] / den if abs(den) > 1e-12 else (1.0 if F[j] >= 0.0 else -1.0) * 1e3
        rest = np.arange(k) != j
        h[rest] = -F[rest] / (lam[rest] - _rfo_shift(lam[rest], F[rest]))

        gc = g - U @ F
        Pc = lambda y: y - U @ (U.T @ y)
        reg = max(abs(float(lam[-1])), 1.0) * 1e-3
        Hc = LinearOperator(Hop.shape, matvec=lambda y: Pc(Hop @ Pc(y)) + reg * y, dtype=np.float64)
        # Compatible with both SciPy <1.12 (tol) and >=1.12 (rtol)
        try:
            xc, info = cg(Hc, -gc, rtol=1e-3, maxiter=150)
        except TypeError:
            xc, info = cg(Hc, -gc, tol=1e-3, maxiter=150)
        if info < 0 or float(xc @ gc) > 0.0:
            xc = -gc / max(float(np.abs(lam).max()) * 10.0, 1.0)

        x = U @ h + Pc(xc)
        if not np.all(np.isfinite(x)):
            return m, E, gn, lam, it, False
        st = float(np.linalg.norm(x)) / np.sqrt(n)
        if st > R:
            x *= R / st
        u3 = to_field(V_tan, U[:, j]) * np.sign(float(U[:, j] @ u))
        v0 = u3
        m = normalize(m + to_field(V_tan, x))

    return m, E, gn, lam, maxit, False
