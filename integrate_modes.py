"""
integrate_modes.py
------------------
Intégration numérique de l'équation radiale de Carter en variable tortue r*,
extraction par projection de Wronskien du rapport de rétrodiffusion interne
et évaluation du facteur conforme bohmien Omega^2(r, theta).

Les inversions proches des horizons sont réalisées en coordonnées logarithmiques
u = ln(r-r_-) et v = ln(r_+-r), afin de conserver eps_minus/eps_plus même
lorsque leur représentation directe en float64 n'est plus résolue.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from kerr_radial import (
    KerrParameters,
    carter_separation_constant,
    effective_schrodinger_potential,
)

K_MINUS_AFFINE_THRESHOLD = 1e-6


def _invert_r_star_offsets(
    params: KerrParameters, r_star: float
) -> tuple[float, float, float]:
    """
    Inversion sans sous-dépassement de r*(r) -> (r, eps_minus, eps_plus).

    La résolution est faite dans u=ln(r-r_-) ou v=ln(r_+-r).
    Les offsets sont retournés séparément pour les calculs sensibles aux horizons.
    """
    span = params.r_plus - params.r_minus
    inv_2kp = 1.0 / (2.0 * params.kappa_plus)
    inv_2km = 1.0 / (2.0 * params.kappa_minus)

    if r_star >= 0.0:
        u_max = np.log(span * (1.0 - 1e-12))
        u_est = -2.0 * params.kappa_minus * (
            r_star - params.r_minus - inv_2kp * np.log(span)
        )
        u_low = min(u_est - 5.0, -50.0)

        def f_u(u: float) -> float:
            em = np.exp(u)
            ep = span - em
            r_val = params.r_minus + em
            return (
                r_val + inv_2kp * np.log(ep) - inv_2km * u - r_star
            )

        while f_u(u_low) < 0.0:
            u_low -= 20.0
            if u_low < -1000.0:
                raise RuntimeError("Échec d'inversion r* -> r (branche r* >= 0).")

        u_sol = brentq(f_u, u_low, u_max, xtol=5e-15, rtol=1e-14)
        em = float(np.exp(u_sol))
        ep = float(span - em)
        r_val = float(params.r_minus + em)
        return r_val, em, ep

    v_max = np.log(span * (1.0 - 1e-12))
    v_est = 2.0 * params.kappa_plus * (
        r_star - params.r_plus + inv_2km * np.log(span)
    )
    v_low = min(v_est - 5.0, -50.0)

    def f_v(v: float) -> float:
        ep = np.exp(v)
        em = span - ep
        r_val = params.r_plus - ep
        return (
            r_val + inv_2kp * v - inv_2km * np.log(em) - r_star
        )

    while f_v(v_low) > 0.0:
        v_low -= 20.0
        if v_low < -1000.0:
            raise RuntimeError("Échec d'inversion r* -> r (branche r* < 0).")

    v_sol = brentq(f_v, v_low, v_max, xtol=5e-15, rtol=1e-14)
    ep = float(np.exp(v_sol))
    em = float(span - ep)
    r_val = float(params.r_plus - ep)
    return r_val, em, ep


def _potential_from_offsets(
    r: float,
    eps_minus: float,
    eps_plus: float,
    params: KerrParameters,
    omega: float,
    l: int,
    m: int,
    mu: float,
) -> float:
    """Évalue W(r) en conservant Delta = -eps_plus*eps_minus."""
    a = params.a
    M = params.M
    delta = -eps_plus * eps_minus
    r2_a2 = r**2 + a**2

    lam = carter_separation_constant(l, m, a, omega, mu)
    H_r = r2_a2 * omega - a * m
    U_kin = (H_r**2 - delta * (mu**2 * r**2 + lam)) / (r2_a2**2)

    V_geom = (delta / (r2_a2**4)) * (
        (2.0 * M * r - 2.0 * a**2) * r2_a2 + 3.0 * (a**2) * delta
    )
    return float(U_kin - V_geom)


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
    eps_minus_grid: Optional[np.ndarray] = None
    eps_plus_grid: Optional[np.ndarray] = None
    W_potential: Optional[np.ndarray] = None
    wronskian_drift: float = 0.0
    asymptotic_basis: str = "plane_wave"

    def summary(self) -> str:
        basis_note = (
            " (base affine – projection ondes planes instable)"
            if self.asymptotic_basis == "affine"
            else ""
        )
        ratio_str = (
            f"{self.reflection_ratio:.6f}"
            if np.isfinite(self.reflection_ratio)
            else "N/A (base affine)"
        )
        return (
            f"a/M = {self.params.a/self.params.M:.4f} | "
            f"k₋ = {self.k_minus:+.6e} | "
            f"|A_out/A_in| = {ratio_str}{basis_note} | "
            f"dérive Wronskien = {self.wronskian_drift:.2e} | "
            f"μ = {self.mu:.3f}"
        )

    @property
    def is_high_quality(self) -> bool:
        return self.wronskian_drift < 1e-6


def integrate_carter_radial(
    params: KerrParameters,
    omega: float = 0.8,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
    r_star_min: float = -35.0,
    r_star_max: float = 35.0,
    num_points: int = 4000,
    rtol: float = 1e-12,
    atol: float = 1e-14,
) -> ScatteringResult:
    """Intègre d²psi/dr*² + W(r(r*)) psi = 0 avec DOP853."""
    if r_star_min >= r_star_max:
        raise ValueError(
            f"r_star_min ({r_star_min}) doit être < r_star_max ({r_star_max})"
        )
    if num_points < 20:
        raise ValueError(f"num_points ({num_points}) doit être >= 20")
    if mu < 0:
        raise ValueError("La masse mu doit être >= 0")
    if abs(params.a) >= params.M:
        raise ValueError("Le spin doit satisfaire |a| < M.")

    k_plus = omega - m * params.omega_H_plus
    k_minus = omega - m * params.omega_H_minus

    phase_init = -k_plus * r_star_min
    psi0 = np.exp(1j * phase_init)
    dpsi0 = -1j * k_plus * psi0
    y0 = np.array(
        [psi0.real, psi0.imag, dpsi0.real, dpsi0.imag], dtype=float
    )

    def rhs(r_star: float, y: np.ndarray) -> np.ndarray:
        r_val, em, ep = _invert_r_star_offsets(params, float(r_star))
        W = _potential_from_offsets(
            r_val, em, ep, params, omega, l, m, mu
        )
        return np.array([y[2], y[3], -W * y[0], -W * y[1]], dtype=float)

    r_star_eval = np.linspace(r_star_min, r_star_max, num_points)

    sol = solve_ivp(
        rhs,
        t_span=(r_star_min, r_star_max),
        y0=y0,
        t_eval=r_star_eval,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )

    if not sol.success:
        raise RuntimeError(f"Échec de l'intégration radiale : {sol.message}")

    psi_arr = sol.y[0] + 1j * sol.y[1]
    dpsi_arr = sol.y[2] + 1j * sol.y[3]

    inversions = [
        _invert_r_star_offsets(params, float(rs)) for rs in sol.t
    ]
    r_arr = np.array([item[0] for item in inversions])
    em_arr = np.array([item[1] for item in inversions])
    ep_arr = np.array([item[2] for item in inversions])

    W_arr = np.array([
        _potential_from_offsets(
            rv, em, ep, params, omega, l, m, mu
        )
        for rv, em, ep in inversions
    ])

    wronskian_series = np.imag(np.conj(psi_arr) * dpsi_arr)
    w_init = float(wronskian_series[0])
    w_scale = max(abs(w_init), 1e-14)
    wronskian_drift = float(
        np.max(np.abs(wronskian_series - w_init)) / w_scale
    )

    rs_end = float(sol.t[-1])
    psi_end = psi_arr[-1]
    dpsi_end = dpsi_arr[-1]

    if abs(k_minus) >= K_MINUS_AFFINE_THRESHOLD:
        A_in = (
            0.5
            * (psi_end + 1j * dpsi_end / k_minus)
            * np.exp(+1j * k_minus * rs_end)
        )
        A_out = (
            0.5
            * (psi_end - 1j * dpsi_end / k_minus)
            * np.exp(-1j * k_minus * rs_end)
        )
        refl_ratio = (
            float(np.abs(A_out) / np.abs(A_in))
            if abs(A_in) > 1e-30
            else float("nan")
        )
        basis = "plane_wave"
    else:
        C_1 = dpsi_end
        C_0 = psi_end - C_1 * rs_end
        A_in = C_0
        A_out = C_1
        refl_ratio = float("nan")
        basis = "affine"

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
        eps_minus_grid=em_arr,
        eps_plus_grid=ep_arr,
        W_potential=W_arr,
        wronskian_drift=wronskian_drift,
        asymptotic_basis=basis,
    )


def compute_conformal_factor_profile(
    res: ScatteringResult,
    theta: float = np.pi / 4.0,
    hbar_over_m: float = 1.0,
    include_angular_term: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcule Q/m² et Omega² le long de la grille radiale.

    Utilise les dérivées analytiques obtenues par l'équation d'onde et
    les offsets eps_minus/eps_plus pour préserver Delta près des horizons.
    """
    p = res.params
    r = res.r_grid
    a = p.a
    M = p.M

    if res.eps_minus_grid is not None and res.eps_plus_grid is not None:
        delta = -res.eps_plus_grid * res.eps_minus_grid
    else:
        delta = (r - p.r_plus) * (r - p.r_minus)

    W_arr = (
        res.W_potential
        if res.W_potential is not None
        else np.array([
            effective_schrodinger_potential(
                float(rv), p, omega=res.omega,
                l=res.l, m=res.m, mu=res.mu
            )
            for rv in r
        ])
    )

    psi = res.psi
    dpsi = res.dpsi_drstar
    d2psi = -W_arr * psi

    A_amp = np.maximum(np.abs(psi), 1e-30)
    dA_drstar = np.real(np.conj(psi) * dpsi) / A_amp
    d2A_drstar2 = (
        np.abs(dpsi)**2
        + np.real(np.conj(psi) * d2psi)
        - dA_drstar**2
    ) / A_amp

    r2_a2 = r**2 + a**2
    dr_drstar = delta / r2_a2
    d2r_drstar2 = (
        dr_drstar
        * (
            (2.0 * r - 2.0 * M) * r2_a2
            - 2.0 * r * delta
        )
        / (r2_a2**2)
    )

    f = r2_a2**(-0.5)
    df_dr = -r * r2_a2**(-1.5)
    d2f_dr2 = (2.0 * r**2 - a**2) * r2_a2**(-2.5)

    df_drstar = df_dr * dr_drstar
    d2f_drstar2 = (
        d2f_dr2 * dr_drstar**2
        + df_dr * d2r_drstar2
    )

    R_amp = np.maximum(A_amp * f, 1e-30)
    dR_drstar = dA_drstar * f + A_amp * df_drstar
    d2R_drstar2 = (
        d2A_drstar2 * f
        + 2.0 * dA_drstar * df_drstar
        + A_amp * d2f_drstar2
    )

    d_delta_dR = (
        (r2_a2**2 / delta) * d2R_drstar2
        + 2.0 * r * dR_drstar
    )

    sigma = r**2 + a**2 * np.cos(theta)**2
    box_R_over_R = d_delta_dR / (sigma * R_amp)

    if include_angular_term:
        sin_th = np.sin(theta)
        if abs(sin_th) < 1e-12:
            raise ValueError(
                "include_angular_term exige sin(theta) != 0"
            )
        lam = carter_separation_constant(
            res.l, res.m, a, res.omega, res.mu
        )
        angular_eig = (
            lam
            + a**2 * (res.omega**2 - res.mu**2)
            * np.cos(theta)**2
            - res.m**2 / sin_th**2
        )
        box_R_over_R = box_R_over_R - angular_eig / sigma

    Q_over_m2 = -(hbar_over_m**2) * box_R_over_R
    omega_sq = 1.0 + Q_over_m2

    return Q_over_m2, omega_sq


def _count_zeros(arr: np.ndarray, atol: float = 1e-12) -> int:
    clean = np.where(np.abs(arr) < atol, 0.0, arr)
    signs = np.sign(clean)
    nonzero = signs[signs != 0]
    if len(nonzero) < 2:
        return 0
    return int(np.sum(np.diff(nonzero) != 0))


def estimate_cauchy_divergence_slope(
    res: ScatteringResult,
    q_over_m2: Optional[np.ndarray] = None,
    tail_fraction: float = 0.2,
    min_points: int = 20,
    q_floor: float = 1e-14,
) -> dict[str, float]:
    """
    Ajuste log-log de |Q|/m² en fonction de eps_minus près de r_-.

    Retourne pente, intercept, R², nombre de points et borne de la fenêtre.
    Le résultat est un diagnostic numérique : une pente proche de -1 est
    compatible avec une loi en eps_minus^(-1), mais ne constitue pas une preuve
    analytique de celle-ci.
    """
    if res.eps_minus_grid is None:
        raise ValueError("eps_minus_grid est requis.")

    if not (0.0 < tail_fraction <= 1.0):
        raise ValueError("tail_fraction doit être dans (0, 1].")

    if q_over_m2 is None:
        q_over_m2, _ = compute_conformal_factor_profile(res)

    eps = np.asarray(res.eps_minus_grid, dtype=float)
    qabs = np.abs(np.asarray(q_over_m2, dtype=float))

    n = len(eps)
    if len(qabs) != n:
        raise ValueError("q_over_m2 et eps_minus_grid doivent avoir la même longueur.")

    start = max(0, int(np.floor((1.0 - tail_fraction) * n)))
    x = eps[start:]
    y = qabs[start:]

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > q_floor)
    )
    x = x[mask]
    y = y[mask]

    if len(x) < min_points:
        raise ValueError(
            f"Pas assez de points asymptotiques valides ({len(x)} < {min_points})."
        )

    lx = np.log(x)
    ly = np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    y_fit = intercept + slope * lx

    ss_res = float(np.sum((ly - y_fit)**2))
    ss_tot = float(np.sum((ly - np.mean(ly))**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "n_points": float(len(x)),
        "eps_min": float(np.min(x)),
        "eps_max": float(np.max(x)),
    }


def compute_bohmian_proper_time(
    res: ScatteringResult,
    omega_sq: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """
    Calcule le temps propre effectif cumulé

        tau_tilde(r*) = integral sqrt(max(Omega², 0)) dr*

    sur la grille inter-horizons du résultat.

    Retourne
    --------
    tau_cumulative : np.ndarray
        Intégrale cumulée depuis r*_min.
    tau_total : float
        Valeur finale sur la fenêtre effectivement intégrée.

    Cette quantité est une intégrale sur une fenêtre finie. Elle ne démontre
    pas à elle seule une divergence asymptotique.
    """
    rs = np.asarray(res.r_star_grid, dtype=float)

    if omega_sq is None:
        _, omega_sq = compute_conformal_factor_profile(res)

    omega_sq = np.asarray(omega_sq, dtype=float)

    if len(rs) != len(omega_sq):
        raise ValueError("omega_sq et r_star_grid doivent avoir la même longueur.")
    if not np.all(np.diff(rs) > 0.0):
        raise ValueError("r_star_grid doit être strictement croissante.")

    integrand = np.sqrt(np.maximum(omega_sq, 0.0))
    increments = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(rs)
    tau_cumulative = np.concatenate(
        ([0.0], np.cumsum(increments))
    )
    return tau_cumulative, float(tau_cumulative[-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Intégration radiale de Carter (r*) et diagnostic bohmien."
    )
    parser.add_argument("--M", type=float, default=1.0)
    parser.add_argument("--a", type=float, default=0.9)
    parser.add_argument("--omega", type=float, default=0.8)
    parser.add_argument("--l", type=int, default=1)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--mu", type=float, default=0.0)
    parser.add_argument("--r-star-min", type=float, default=-35.0)
    parser.add_argument("--r-star-max", type=float, default=35.0)
    parser.add_argument("--num-points", type=int, default=4000)
    parser.add_argument("--theta", type=float, default=np.pi / 4.0)
    parser.add_argument(
        "--include-angular-term",
        action="store_true",
        help="Inclut la contribution angulaire dans le diagnostic de Box R/R."
    )
    parser.add_argument(
        "--hbar-over-m",
        type=float,
        default=1.0,
        help="Rapport hbar/m utilisé dans Q/m²."
    )
    parser.add_argument(
        "--tail-fraction",
        type=float,
        default=0.2,
        help="Fraction terminale utilisée pour l'ajustement log-log."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    params = KerrParameters(M=args.M, a=args.a)
    res = integrate_carter_radial(
        params=params,
        omega=args.omega,
        l=args.l,
        m=args.m,
        mu=args.mu,
        r_star_min=args.r_star_min,
        r_star_max=args.r_star_max,
        num_points=args.num_points,
    )

    q_over_m2, omega_sq = compute_conformal_factor_profile(
        res,
        theta=args.theta,
        hbar_over_m=args.hbar_over_m,
        include_angular_term=args.include_angular_term,
    )

    slope = estimate_cauchy_divergence_slope(
        res,
        q_over_m2=q_over_m2,
        tail_fraction=args.tail_fraction,
    )

    tau_cumulative, tau_total = compute_bohmian_proper_time(
        res,
        omega_sq=omega_sq,
    )

    print("=== Kerr Bohmian Quantum Probe ===")
    print(res.summary())
    print(
        f"Q/m² : min={np.nanmin(q_over_m2):+.6e} | "
        f"max={np.nanmax(q_over_m2):+.6e}"
    )
    print(
        f"Omega² : min={np.nanmin(omega_sq):+.6e} | "
        f"max={np.nanmax(omega_sq):+.6e} | "
        f"changements de signe={_count_zeros(omega_sq)}"
    )
    print(
        "Pente log-log |Q|/m² ~ eps_minus^p : "
        f"p={slope['slope']:+.6f} | R²={slope['r2']:.6f} | "
        f"n={int(slope['n_points'])}"
    )
    print(
        f"Temps propre effectif intégré sur "
        f"[{args.r_star_min}, {args.r_star_max}] : {tau_total:.12e}"
    )
    print(
        f"eps_minus terminal = {res.eps_minus_grid[-1]:.6e} | "
        f"eps_plus initial = {res.eps_plus_grid[0]:.6e}"
    )


if __name__ == "__main__":
    main()
