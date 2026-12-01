"""
integrate_modes.py
------------------
Intégration numérique sans raideur de l'équation radiale de Carter en variable tortue r*,
extraction par projection de Wronskien du rapport de rétrodiffusion interne |A_out / A_in|
(avec bascule en base affine {1, r*} lorsque |k_-| < 1e-6), et évaluation du facteur
conforme bohmien Omega^2(r, theta).
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from kerr_radial import (
    KerrParameters,
    effective_schrodinger_potential,
)


@dataclass
class ScatteringResult:
    """Résultats de l'intégration radiale entre r_+ et r_-."""
    params: KerrParameters
    omega: float
    l: int
    m: int
    mu: float
    k_plus: float
    k_minus: float
    A_in: complex
    A_out: complex
    reflection_ratio: float
    r_star_grid: np.ndarray
    r_grid: np.ndarray
    psi: np.ndarray
    dpsi_drstar: np.ndarray


def integrate_carter_radial(
    params: KerrParameters,
    omega: float = 0.8,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
    r_star_min: float = -35.0,
    r_star_max: float = 35.0,
    num_points: int = 4000,
) -> ScatteringResult:
    """
    Intègre d^2(psi)/d(r*)^2 + W(r(r*)) * psi = 0 depuis le voisinage de r_+ (r_star_min)
    vers le voisinage de r_- (r_star_max).

    Condition initiale : mode purement entrant à travers l'horizon externe r_+ :
        psi(r*) ~ exp(-i * k_+ * r*)  pour r* -> -infini.
    """
    k_plus = omega - m * params.omega_H_plus
    k_minus = omega - m * params.omega_H_minus

    phase_init = -k_plus * r_star_min
    psi0 = np.exp(1j * phase_init)
    dpsi0 = -1j * k_plus * psi0

    y0 = np.array([psi0.real, psi0.imag, dpsi0.real, dpsi0.imag], dtype=float)

    def rhs(r_star: float, y: np.ndarray) -> np.ndarray:
        r_val = params.r_from_r_star(r_star)
        W = effective_schrodinger_potential(
            r_val, params, omega=omega, l=l, m=m, mu=mu
        )
        return np.array([y[2], y[3], -W * y[0], -W * y[1]], dtype=float)

    r_star_eval = np.linspace(r_star_min, r_star_max, num_points)

    sol = solve_ivp(
        rhs,
        t_span=(r_star_min, r_star_max),
        y0=y0,
        t_eval=r_star_eval,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )

    if not sol.success:
        raise RuntimeError(f"Échec de l'intégration radiale : {sol.message}")

    psi_arr = sol.y[0] + 1j * sol.y[1]
    dpsi_arr = sol.y[2] + 1j * sol.y[3]
    r_arr = np.array([params.r_from_r_star(rs) for rs in sol.t])

    rs_end = sol.t[-1]
    psi_end = psi_arr[-1]
    dpsi_end = dpsi_arr[-1]

    if abs(k_minus) >= 1e-6:
        A_in = 0.5 * (psi_end + 1j * dpsi_end / k_minus) * np.exp(1j * k_minus * rs_end)
        A_out = 0.5 * (psi_end - 1j * dpsi_end / k_minus) * np.exp(-1j * k_minus * rs_end)
        refl_ratio = float(np.abs(A_out) / np.abs(A_in))
    else:
        # Base affine {1, r*} pour k_- -> 0 : psi(r*) = C_0 + C_1 * r*
        C_1 = dpsi_end
        C_0 = psi_end - C_1 * rs_end
        A_in = C_0
        A_out = C_1
        refl_ratio = float("nan")

    return ScatteringResult(
        params=params,
        omega=omega,
        l=l,
        m=m,
        mu=mu,
        k_plus=k_plus,
        k_minus=k_minus,
        A_in=A_in,
        A_out=A_out,
        reflection_ratio=refl_ratio,
        r_star_grid=sol.t,
        r_grid=r_arr,
        psi=psi_arr,
        dpsi_drstar=dpsi_arr,
    )


def compute_conformal_factor_profile(
    res: ScatteringResult,
    theta: float = np.pi / 4.0,
    hbar_over_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcule le facteur conforme bohmien Omega^2(r, theta) = 1 - (hbar/m)^2 * (Box R / R)
    le long de la grille radiale intégrée à angle polaire theta fixé.

    Retourne :
        (Q_over_m2, omega_squared)
    """
    p = res.params
    r = res.r_grid
    a = p.a

    R_amp = np.abs(res.psi) / np.sqrt(r**2 + a**2)
    delta = (r - p.r_plus) * (r - p.r_minus)

    dR_drstar = np.gradient(R_amp, res.r_star_grid, edge_order=2)
    d2R_drstar2 = np.gradient(dR_drstar, res.r_star_grid, edge_order=2)

    d_delta_dR = ((r**2 + a**2) ** 2 / delta) * d2R_drstar2 + 2.0 * r * dR_drstar

    sigma = r**2 + (a**2) * (np.cos(theta) ** 2)
    box_R_over_R = d_delta_dR / (sigma * R_amp)

    Q_over_m2 = -(hbar_over_m**2) * box_R_over_R
    omega_sq = 1.0 + Q_over_m2

    return Q_over_m2, omega_sq


if __name__ == "__main__":
    print("=== Intégration numérique des modes de Carter (M=1.0, omega=0.8, l=1, m=1) ===")
    for spin in [0.500, 0.900, 0.990, 0.999]:
        params = KerrParameters(M=1.0, a=spin)
        r_star_upper = min(60.0, max(25.0, 2.5 / params.kappa_minus))
        res = integrate_carter_radial(
            params=params,
            omega=0.8,
            l=1,
            m=1,
            mu=0.0,
            r_star_min=-25.0,
            r_star_max=r_star_upper,
            num_points=5000,
        )
        Q_m2, omega_sq = compute_conformal_factor_profile(res, theta=np.pi / 4.0)
        n_sign_changes = int(np.sum(np.diff(np.sign(omega_sq)) != 0))
        print(
            f"a/M = {spin:5.3f} | k_- = {res.k_minus:+.4f} | "
            f"|A_out/A_in| = {res.reflection_ratio:.4f} | "
            f"Zéros de Omega^2 = {n_sign_changes:3d} | "
            f"max|Q/m^2| = {np.max(np.abs(Q_m2)):.3e}"
        )
