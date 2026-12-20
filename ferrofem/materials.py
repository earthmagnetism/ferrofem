"""Temperature-dependent micromagnetic material parameters (MERRILL Material_Parameters.f90)."""

import math

MU0 = 4.0e-7 * math.pi
KB = 1.380649e-23
GAMMA_E = 1.76085963023e11  # rad / (s * T), CODATA 2018


def iron(TC: float, alpha: float = 0.01) -> dict:
    """Pure alpha-Fe constants (TC in deg C): Ms, A and K1 from MERRILL 2.2.1 ``Iron(TCelsius)``; K2 = 0.

    Convention: K2 = 0 at all temperatures. MERRILL 2.2.1 recommends this in its source comment
    (Graham 1958 measured K2 at least 100 times smaller than Honda et al. 1928), but its code still sets a
    nonzero piecewise K2 (from Honda et al.) for 282 K < T <= 877 K. To reproduce K2 = 0 in MERRILL, add
    ``Set: K2 = 0`` after ``Material: Type=Iron, TempC=...``. K1 keeps MERRILL's 480/456 rescaling.
    Coefficients are kept as exact decimals; MERRILL 2.2.1 stores them as single-precision literals,
    which shifts its Ms by 1.9e-4 (A 1.4e-5, K1 5e-6) at 590 C through cancellation in the T^9 polynomial.
    """
    T = TC + 273.0
    A = (
        -1.8952e-12
        + 3.0657e-13 * T
        - 1.599e-15 * T**2
        + 4.0151e-18 * T**3
        - 5.3728e-21 * T**4
        + 3.6501e-24 * T**5
        - 9.9515e-28 * T**6
    )
    Ms = (
        1.75221e6
        - 1.21716e3 * T
        + 33.3368 * T**2
        - 0.363228 * T**3
        + 1.96713e-3 * T**4
        - 5.98015e-6 * T**5
        + 1.06587e-8 * T**6
        - 1.1048e-11 * T**7
        + 6.16143e-15 * T**8
        - 1.42904e-18 * T**9
    )
    K1 = (
        54967.1
        + 44.2946 * T
        - 0.426485 * T**2
        + 0.000811152 * T**3
        - 1.07579e-6 * T**4
        + 8.83207e-10 * T**5
        - 2.90947e-13 * T**6
    ) * (480.0 / 456.0)
    return {"Ms": Ms, "A": A, "K1": K1, "K2": 0.0, "alpha": alpha, "T_K": TC + 273.15}


def magnetite(TC: float, alpha: float = 0.063) -> dict:
    """Fe3O4 magnetite constants of MERRILL 2.2.1 ``Magnetite(TCelsius)`` (TC in deg C, Tc = 580 C).

    Cubic regime above the Verwey transition only (-153 C < TC <= 580 C). Includes the second cubic
    constant K2, as MERRILL does, so energies match ``Material: Type=Magnetite, TempC=TC``.
    Below -153 C MERRILL switches to a monoclinic anisotropy, which ferrofem does not implement.
    """
    if TC <= -153.0:
        raise ValueError("magnetite(): below the Verwey transition (TC <= -153 C) MERRILL uses a monoclinic "
                         "anisotropy that ferrofem does not implement")
    if TC > 580.0:
        return {"Ms": 0.0, "A": 0.0, "K1": 0.0, "K2": 0.0, "alpha": alpha, "T_K": TC + 273.15}
    tn = 1.0 - TC / 580.0
    if tn <= 1.0346:  # -20.09 C <= TC <= 580 C
        Ms = 1e5 * (4.8944 * tn ** 4.0833e-1)
    else:  # -153 C < TC < -20.09 C
        Ms = 1e5 * (-1.8774e1 * tn**2 + 4.1848e1 * tn - 1.8237e1)
    if TC >= 19.0:
        A = 1e-11 * (1.3763 * tn ** 6.6809e-1)
    else:
        A = 1e-11 * (6.8003e-10 * Ms ** 1.6356)
    K1 = 1e4 * (1.4951e1 * tn**6 - 3.2908e1 * tn**5 + 2.3098e1 * tn**4 - 6.5297 * tn**3)
    K2 = 1e4 * (1.3976 * tn**6 - 1.7253 * tn**5)
    return {"Ms": Ms, "A": A, "K1": K1, "K2": K2, "alpha": alpha, "T_K": TC + 273.15}


def hematite(TC: float = 20.0, alpha: float = 1e-3, H_E_T: float = 900.0) -> dict:
    """Canted antiferromagnetic alpha-Fe2O3 hematite above Morin transition (T_M ~ -13 C, T_N = 675 C).

    Includes weak canted net moment Ms (~2.2 kA/m), sublattice magnetization M_sub (~8.7e5 A/m),
    strong basal easy-plane anisotropy (Ku1_uni < 0), basal 6-fold triaxial anisotropy (K3_hex),
    and inter-sublattice exchange field H_E_T (~900 T) for exact AFM Langer HTST.
    """
    Tn = 675.0
    tau = max((Tn - TC) / (Tn - 20.0), 0.0)
    m_scale = tau ** 0.36 if tau > 0 else 0.0
    Ms_canted = 2200.0 * m_scale
    M_sub = 8.7e5 * m_scale
    A = 1.5e-11 * (m_scale ** 1.8)
    Ku1_uni = -2.0e4 * (m_scale ** 2.0)  # easy basal plane (c-axis is hard)
    K3_hex = 20.0 * (m_scale ** 6.0)     # weak basal 6-fold anisotropy (often stress-dominated)
    return {
        "Ms": Ms_canted,
        "M_sub": M_sub,
        "A": A,
        "K1": 0.0,
        "K2": 0.0,
        "Ku1_uni": Ku1_uni,
        "K3_hex": K3_hex,
        "H_E_T": H_E_T * m_scale,
        "mode": "afm",
        "alpha": alpha,
        "T_K": TC + 273.15,
    }


def titanomagnetite(x: float = 0.6, TC: float = 20.0, alpha: float = 0.05) -> dict:
    """Ti-substituted magnetite Fe_{3-x}Ti_x O_4 (0 <= x <= 0.8; TM60 has Tc ~ 150 C)."""
    x = float(max(0.0, min(0.8, x)))
    Tc = 580.0 - 715.0 * x
    if TC >= Tc:
        return {"Ms": 0.0, "A": 0.0, "K1": 0.0, "K2": 0.0, "alpha": alpha, "T_K": TC + 273.15}
    tau = (Tc - TC) / max(Tc - 20.0, 1.0)
    m_scale = max(tau, 0.0) ** 0.43
    Ms_20 = 4.8e5 * (1.0 - 1.25 * x)
    Ms = max(Ms_20, 1.0e4) * m_scale
    A = 1.33e-11 * (1.0 - 0.85 * x) * (m_scale ** 1.7)
    K1 = -1.33e4 * (1.0 - 1.40 * x) * (m_scale ** 2.8)
    return {"Ms": Ms, "A": A, "K1": K1, "K2": 0.0, "alpha": alpha, "T_K": TC + 273.15}


def pyrrhotite(TC: float = 20.0, alpha: float = 0.05) -> dict:
    """Monoclinic 4C pyrrhotite Fe7S8 (Tc = 320 C) with strong basal easy-plane & triaxial anisotropy."""
    Tc = 320.0
    tau = max((Tc - TC) / (Tc - 20.0), 0.0)
    m_scale = tau ** 0.40 if tau > 0 else 0.0
    return {
        "Ms": 8.0e4 * m_scale,
        "A": 1.0e-11 * (m_scale ** 1.7),
        "K1": 0.0,
        "K2": 0.0,
        "Ku1_uni": -3.0e5 * (m_scale ** 2.0),
        "K3_hex": 3.5e4 * (m_scale ** 3.0),
        "alpha": alpha,
        "T_K": TC + 273.15,
    }


def greigite(TC: float = 20.0, alpha: float = 0.05) -> dict:
    """Cubic ferrimagnetic greigite Fe3S4 (Tc ~ 330 C, K1 > 0)."""
    Tc = 330.0
    tau = max((Tc - TC) / (Tc - 20.0), 0.0)
    m_scale = tau ** 0.42 if tau > 0 else 0.0
    return {
        "Ms": 2.7e5 * m_scale,
        "A": 6.0e-12 * (m_scale ** 1.7),
        "K1": 2.0e4 * (m_scale ** 2.8),
        "K2": 0.0,
        "alpha": alpha,
        "T_K": TC + 273.15,
    }


def permalloy(TC: float = 20.0, alpha: float = 0.01) -> dict:
    """Soft ferromagnetic Permalloy (Ni80Fe20, room-temperature benchmark standard)."""
    return {"Ms": 8.0e5, "A": 1.3e-11, "K1": 0.0, "K2": 0.0, "alpha": alpha, "T_K": TC + 273.15}


def cobalt(TC: float = 20.0, alpha: float = 0.02) -> dict:
    """hcp Cobalt with strong uniaxial magnetocrystalline anisotropy along c-axis."""
    return {
        "Ms": 1.4e6,
        "A": 3.0e-11,
        "K1": 0.0,
        "K2": 0.0,
        "Ku1_uni": 5.2e5,
        "Ku2_uni": 1.0e5,
        "alpha": alpha,
        "T_K": TC + 273.15,
    }
