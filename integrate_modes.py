"""
integrate_modes.py
------------------
Intégration numérique de l'équation radiale de Carter en variable tortue r*,
extraction par projection de Wronskien du rapport de rétrodiffusion interne
et évaluation du facteur conforme bohmien Omega^2(r, theta).

Les inversions proches des horizons sont réalisées en coordonnées logarithmiques
u = ln(r - r_-) et v = ln(r_+ - r), afin de conserver eps_minus/eps_plus sans
sous-dépassement en précision double (float64).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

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
) -> Tuple[float, float, float]:
    """
    Inversion robuste et sans sous-dépassement de r*(r) -> (r, eps_minus, eps_plus).
    Résolution par brentq dans u = ln(r - r_-) ou v = ln(r_+ - r).
    """
    span = params.r_plus - params.r_minus
    inv_2kp = 1.0 / (2.0 * params.kappa_plus)
    inv_2km = 1.0 / (2.0 * params.kappa_minus)

    if r_star >= 0.0:
        # Branche r* >= 0 : approche de r_-
        # r* = r + inv_2kp * ln(r_+ - r) - inv_2km * ln(r - r_-)
        # Asymptotiquement : r* ~ r_- + inv_2kp * ln(span) - inv_2km * u
        # => u_est ~ -2*kappa_minus * (r* - r_- - inv_2kp * ln(span))
        u_max = np.log(span * (1.0 - 1e-12))
        u_est = -2.0 * params.kappa_minus * (
            r_star - params.r_minus - inv_2kp * np.log(span)
        )
        u_low = min(u_est - 5.0, -10.0)

        def f_u(u: float) -> float:
            em = np.exp(u)
            ep = max(span - em, 1e-300)
            r_val = params.r_minus + em
            return r_val + inv_2kp * np.log(ep) - inv_2km * u - r_star

        # Cadrage garanti
        while f_u(u_low) < 0.0:
            u_low -= 15.0
            if u_low < -700.0:
                # Plafond inférieur float64 pour exp(u)
                u_low = -700.0
                break

        u_sol = brentq(f_u, u_low, u_max, xtol=1e-15, rtol=1e-14)
        em = float(np.exp(u_sol))
        ep = float(span - em)
        r_val = float(params.r_minus + em)
        return r_val, em, ep

    # Branche r* < 0 : approche de r_+
    # r* ~ r_+ + inv_2kp * v - inv_2km * ln(span)
    # => v_est ~ 2*kappa_plus * (r* - r_+ + inv_2km * ln(span))
    v_max = np.log(span * (1.0 - 1e-12))
    v_est = 2.0 * params.kappa_plus * (
        r_star - params.r_plus + inv_2km * np.log(span)
    )
    v_low = min(v_est - 5.0, -10.0)

    def f_v(v: float) -> float:
        ep = np.exp(v)
        em = max(span - ep, 1e-300)
        r_val = params.r_plus - ep
        return r_val + inv_2kp * v - inv_2km * np.log(em) - r_star

    while f_v(v_low) > 0.0:
        v_low -= 15.0
        if v_low < -700.0:
            v_low = -700.0
            break

    v_sol = brentq(f_v, v_low, v_max, xtol=1e-15, rtol=1e-14)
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
    """Évalue le potentiel effectif de Carter W(r) avec Delta = -eps_plus * eps_minus."""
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
    """Résultats complets de l'intégration radiale inter-horizons."""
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
            " (base affine – projection ondes planes singulière)"
            if self.asymptotic_basis == "affine"
            else ""
        )
        ratio_str = (
            f"{self.reflection_ratio:.6f}"
            if np.isfinite(self.reflection_ratio)
            else "N/A"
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
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> ScatteringResult:
    """Intègre d²psi/dr*² + W(r(r*)) psi = 0 avec DOP853."""
    if r_star_min >= r_star_max:
        raise ValueError(f"r_star_min ({r_star_min}) doit être < r_star_max ({r_star_max})")
    if num_points < 20:
        raise ValueError(f"num_points ({num_points}) doit être >= 20")
    if mu < 0.0:
        raise ValueError("La masse mu doit être >= 0")
    if abs(params.a) >= params.M:
        raise ValueError("Le spin doit satisfaire |a| < M.")

    k_plus = omega - m * params.omega_H_plus
    k_minus = omega - m * params.omega_H_minus

    # Condition initiale à l'horizon des événements (r* -> -inf) : onde purement entrante
    phase_init = -k_plus * r_star_min
    psi0 = np.exp(1j * phase_init)
    dpsi0 = -1j * k_plus * psi0
    y0 = np.array([psi0.real, psi0.imag, dpsi0.real, dpsi0.imag], dtype=float)

    def rhs(r_star: float, y: np.ndarray) -> np.ndarray:
        r_val, em, ep = _invert_r_star_offsets(params, float(r_star))
        W = _potential_from_offsets(r_val, em, ep, params, omega, l, m, mu)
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
    )

    if not sol.success:
        raise RuntimeError(f"Échec de l'intégration radiale : {sol.message}")

    psi_arr = sol.y[0] + 1j * sol.y[1]
    dpsi_arr = sol.y[2] + 1j * sol.y[3]

    inversions = [_invert_r_star_offsets(params, float(rs)) for rs in sol.t]
    r_arr = np.array([item[0] for item in inversions])
    em_arr = np.array([item[1] for item in inversions])
    ep_arr = np.array([item[2] for item in inversions])

    W_arr = np.array([
        _potential_from_offsets(rv, em, ep, params, omega, l, m, mu)
        for rv, em, ep in inversions
    ])

    # Suivi du Wronskien : Im(psi^* * dpsi/dr*)
    wronskian_series = np.imag(np.conj(psi_arr) * dpsi_arr)
    w_init = float(wronskian_series[0])
    w_scale = max(abs(w_init), 1e-14)
    wronskian_drift = float(np.max(np.abs(wronskian_series - w_init)) / w_scale)

    rs_end = float(sol.t[-1])
    psi_end = psi_arr[-1]
    dpsi_end = dpsi_arr[-1]

    if abs(k_minus) >= K_MINUS_AFFINE_THRESHOLD:
        A_in = 0.5 * (psi_end + 1j * dpsi_end / k_minus) * np.exp(+1j * k_minus * rs_end)
        A_out = 0.5 * (psi_end - 1j * dpsi_end / k_minus) * np.exp(-1j * k_minus * rs_end)
        refl_ratio = (
            float(np.abs(A_out) / np.abs(A_in)) if abs(A_in) > 1e-30 else float("nan")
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
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcule Q/m² et Omega² le long de la grille radiale.
    Utilise les dérivées directes de l'amplitude R(r) = psi(r*)/(r²+a²)^(1/2).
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
                float(rv), p, omega=res.omega, l=res.l, m=res.m, mu=res.mu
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
        np.abs(dpsi)**2 + np.real(np.conj(psi) * d2psi) - dA_drstar**2
    ) / A_amp

    r2_a2 = r**2 + a**2
    dr_drstar = delta / r2_a2
    d2r_drstar2 = (
        dr_drstar * ((2.0 * r - 2.0 * M) * r2_a2 - 2.0 * r * delta) / (r2_a2**2)
    )

    f = r2_a2**(-0.5)
    df_dr = -r * r2_a2**(-1.5)
    d2f_dr2 = (2.0 * r**2 - a**2) * r2_a2**(-2.5)

    df_drstar = df_dr * dr_drstar
    d2f_drstar2 = d2f_dr2 * (dr_drstar**2) + df_dr * d2r_drstar2

    R_amp = np.maximum(A_amp * f, 1e-30)
    dR_drstar = dA_drstar * f + A_amp * df_drstar
    d2R_drstar2 = (
        d2A_drstar2 * f + 2.0 * dA_drstar * df_drstar + A_amp * d2f_drstar2
    )

    d_delta_dR = (r2_a2**2 / delta) * d2R_drstar2 + 2.0 * r * dR_drstar

    sigma = r**2 + (a**2) * (np.cos(theta)**2)
    box_R_over_R = d_delta_dR / (sigma * R_amp)

    if include_angular_term:
        sin_th = np.sin(theta)
        if abs(sin_th) < 1e-12:
            raise ValueError("include_angular_term exige sin(theta) != 0.")
        lam = carter_separation_constant(res.l, res.m, a, res.omega, res.mu)
        angular_eig = (
            lam + (a**2) * (res.omega**2 - res.mu**2) * (np.cos(theta)**2)
            - (res.m**2) / (sin_th**2)
        )
        box_R_over_R = box_R_over_R - angular_eig / sigma

    Q_over_m2 = -(hbar_over_m**2) * box_R_over_R
    omega_sq = 1.0 + Q_over_m2

    return Q_over_m2, omega_sq


def count_sign_changes(arr: np.ndarray, atol: float = 1e-12) -> int:
    """Compte les changements de signe stricts en ignorant le bruit résiduel."""
    clean = np.asarray(arr, dtype=float).copy()
    clean[np.abs(clean) < atol] = 0.0
    signs = np.sign(clean)
    nonzero = signs[signs != 0.0]
    if nonzero.size < 2:
        return 0
    return int(np.sum(np.diff(nonzero) != 0.0))


def locate_first_zero_offset(
    r_grid: np.ndarray,
    values: np.ndarray,
    r_ref: float,
) -> float:
    """
    Localise par interpolation linéaire le premier zéro de values(r)
    et retourne son décalage (r_zero - r_ref).
    """
    r = np.asarray(r_grid, dtype=float)
    y = np.asarray(values, dtype=float)

    valid = np.isfinite(r) & np.isfinite(y)
    if np.count_nonzero(valid) < 2:
        return float("nan")

    r = r[valid]
    y = y[valid]

    changes = np.where(np.signbit(y[:-1]) != np.signbit(y[1:]))[0]
    if changes.size == 0:
        return float("nan")

    i = int(changes[0])
    r0, r1 = r[i], r[i + 1]
    y0, y1 = y[i], y[i + 1]

    if y1 == y0:
        r_zero = 0.5 * (r0 + r1)
    else:
        frac = np.clip(-y0 / (y1 - y0), 0.0, 1.0)
        r_zero = r0 + frac * (r1 - r0)

    return float(r_zero - r_ref)


def estimate_cauchy_divergence_slope(
    res: ScatteringResult,
    q_over_m2: Optional[np.ndarray] = None,
    tail_fraction: float = 0.2,
    min_points: int = 20,
    q_floor: float = 1e-14,
) -> dict[str, float]:
    """Régression log-log de |Q|/m² en fonction de eps_minus près de r_-."""
    if res.eps_minus_grid is None:
        raise ValueError("eps_minus_grid est requis.")
    if not (0.0 < tail_fraction <= 1.0):
        raise ValueError("tail_fraction doit être dans (0, 1].")

    if q_over_m2 is None:
        q_over_m2, _ = compute_conformal_factor_profile(res)

    eps = np.asarray(res.eps_minus_grid, dtype=float)
    qabs = np.abs(np.asarray(q_over_m2, dtype=float))

    if len(qabs) != len(eps):
        raise ValueError("q_over_m2 et eps_minus_grid doivent avoir la même taille.")

    start = max(0, int(np.floor((1.0 - tail_fraction) * len(eps))))
    x = eps[start:]
    y = qabs[start:]

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > q_floor)
    x = x[mask]
    y = y[mask]

    if len(x) < min_points:
        raise ValueError(f"Pas assez de points valides ({len(x)} < {min_points}).")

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
) -> Tuple[np.ndarray, float]:
    """Calcule le temps propre effectif cumulé int sqrt(max(Omega², 0)) dr*."""
    rs = np.asarray(res.r_star_grid, dtype=float)
    if omega_sq is None:
        _, omega_sq = compute_conformal_factor_profile(res)

    omega_sq = np.asarray(omega_sq, dtype=float)
    if len(rs) != len(omega_sq):
        raise ValueError("Dimensions incompatibles entre r_star et omega_sq.")

    integrand = np.sqrt(np.maximum(omega_sq, 0.0))
    increments = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(rs)
    tau_cumulative = np.concatenate(([0.0], np.cumsum(increments)))
    return tau_cumulative, float(tau_cumulative[-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Intégration de Carter et diagnostic de Bohm.")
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
    parser.add_argument("--include-angular-term", action="store_true")
    parser.add_argument("--hbar-over-m", type=float, default=1.0)
    parser.add_argument("--tail-fraction", type=float, default=0.2)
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
        res, q_over_m2=q_over_m2, tail_fraction=args.tail_fraction
    )
    _, tau_total = compute_bohmian_proper_time(res, omega_sq=omega_sq)

    print("=== Kerr Bohmian Quantum Probe ===")
    print(res.summary())
    print(f"Q/m² : min={np.nanmin(q_over_m2):+.6e} | max={np.nanmax(q_over_m2):+.6e}")
    print(f"Omega² : zéros={count_sign_changes(omega_sq)}")
    print(f"Pente log-log (p) = {slope['slope']:+.6f} | R² = {slope['r2']:.6f}")
    print(f"Temps propre effectif tau = {tau_total:.10e}")


if __name__ == "__main__":
    main()
