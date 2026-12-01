"""
integrate_modes.py
------------------
Intégration numérique haute fidélité de l'équation radiale de Carter en variable
tortue r*, extraction par projection de Wronskien du rapport de rétrodiffusion
interne et évaluation analytique/numérique du facteur conforme bohmien
Omega^2(r, theta) ainsi que du potentiel quantique Q(r, theta) / m^2.

Les inversions proches des horizons sont réalisées en coordonnées logarithmiques
u = ln(r - r_-) et v = ln(r_+ - r), afin de conserver eps_minus et eps_plus
explicitement, même lorsque leur représentation directe en virgule flottante
double précision (IEEE 754 float64) subit un sous-dépassement d'ordre de grandeur.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from kerr_radial import (
    KerrParameters,
    carter_separation_constant,
    effective_schrodinger_potential,
)

# Seuil en deçà duquel la projection en ondes planes devient singulière
# et impose une bascule sur base polynomiale/affine {1, r*}
K_MINUS_AFFINE_THRESHOLD: float = 1e-6


def _invert_r_star_offsets(
    params: KerrParameters,
    r_star: float,
) -> Tuple[float, float, float]:
    """
    Inversion sans sous-dépassement de la relation r*(r) -> (r, eps_minus, eps_plus).

    Paramètres
    ----------
    params : KerrParameters
        Paramètres du trou noir de Kerr (M, a, r_plus, r_minus, kappa_plus, kappa_minus).
    r_star : float
        Coordonnée tortue de Carter.

    Retours
    -------
    r_val : float
        Rayon de Boyer-Lindquist reconstruit.
    eps_minus : float
        Distance à l'horizon interne : r - r_-.
    eps_plus : float
        Distance à l'horizon externe : r_+ - r.

    Notes méthodologiques
    ---------------------
    La coordonnée tortue inter-horizons s'écrit formellement :
        r* = r + (1 / (2 kappa_+)) * ln(r_+ - r) - (1 / (2 kappa_-)) * ln(r - r_-)
    Pour r* -> +inf, r -> r_-, le terme dominant est -ln(r - r_-) / (2 kappa_-).
    Pour r* -> -inf, r -> r_+, le terme dominant est +ln(r_+ - r) / (2 kappa_+).
    L'inversion est résolue dans les variables u = ln(r - r_-) ou v = ln(r_+ - r).
    """
    span: float = float(params.r_plus - params.r_minus)
    if span <= 0.0:
        raise ValueError("L'écart entre horizons (r_+ - r_-) doit être strictement positif.")

    inv_2kp: float = 1.0 / (2.0 * float(params.kappa_plus))
    inv_2km: float = 1.0 / (2.0 * float(params.kappa_minus))

    if r_star >= 0.0:
        # -------------------------------------------------------------
        # Branche r* >= 0 : voisinage immédiat de l'horizon interne r_-
        # -------------------------------------------------------------
        u_max: float = float(np.log(span * (1.0 - 1e-12)))
        
        # Estimation asymptotique initiale
        # r* ~ r_- + inv_2kp * ln(span) - inv_2km * u
        # u ~ -2 * kappa_- * (r* - r_- - inv_2kp * ln(span))
        u_est: float = -2.0 * float(params.kappa_minus) * (
            r_star - float(params.r_minus) - inv_2kp * float(np.log(span))
        )
        u_low: float = min(u_est - 5.0, -25.0)

        def f_u(u_val: float) -> float:
            em: float = math.exp(u_val)
            ep: float = span - em
            if ep <= 0.0:
                ep = sys.float_info.min
            r_eval: float = float(params.r_minus) + em
            return float(r_eval + inv_2kp * math.log(ep) - inv_2km * u_val - r_star)

        # Extension dynamique des bornes pour encadrer la racine sans crash
        f_low: float = f_u(u_low)
        iteration_guard: int = 0
        while f_low < 0.0:
            u_low -= 15.0
            iteration_guard += 1
            if u_low < -705.0:  # Limite d'exponentiation float64
                u_low = -705.0
                break
            f_low = f_u(u_low)
            if iteration_guard > 100:
                break

        f_max: float = f_u(u_max)
        if f_low * f_max > 0.0:
            # Sécurité de convergence : recherche de repli
            u_low = -700.0
            u_max = math.log(span * 0.999999999999)

        try:
            u_sol: float = brentq(f_u, u_low, u_max, xtol=1e-15, rtol=1e-14, maxiter=200)
        except ValueError as err:
            raise RuntimeError(
                f"Échec d'inversion r* -> r (branche r* >= 0) à r* = {r_star:.8e} : {err}"
            ) from err

        eps_minus: float = float(math.exp(u_sol))
        eps_plus: float = float(span - eps_minus)
        r_val: float = float(params.r_minus) + eps_minus
        return r_val, eps_minus, eps_plus

    else:
        # -------------------------------------------------------------
        # Branche r* < 0 : voisinage immédiat de l'horizon externe r_+
        # -------------------------------------------------------------
        v_max: float = float(np.log(span * (1.0 - 1e-12)))
        
        # Estimation asymptotique initiale
        # r* ~ r_+ + inv_2kp * v - inv_2km * ln(span)
        # v ~ 2 * kappa_+ * (r* - r_+ + inv_2km * ln(span))
        v_est: float = 2.0 * float(params.kappa_plus) * (
            r_star - float(params.r_plus) + inv_2km * float(np.log(span))
        )
        v_low: float = min(v_est - 5.0, -25.0)

        def f_v(v_val: float) -> float:
            ep: float = math.exp(v_val)
            em: float = span - ep
            if em <= 0.0:
                em = sys.float_info.min
            r_eval: float = float(params.r_plus) - ep
            return float(r_eval + inv_2kp * v_val - inv_2km * math.log(em) - r_star)

        f_low_v: float = f_v(v_low)
        iteration_guard_v: int = 0
        while f_low_v > 0.0:
            v_low -= 15.0
            iteration_guard_v += 1
            if v_low < -705.0:
                v_low = -705.0
                break
            f_low_v = f_v(v_low)
            if iteration_guard_v > 100:
                break

        f_max_v: float = f_v(v_max)
        if f_low_v * f_max_v > 0.0:
            v_low = -700.0
            v_max = math.log(span * 0.999999999999)

        try:
            v_sol: float = brentq(f_v, v_low, v_max, xtol=1e-15, rtol=1e-14, maxiter=200)
        except ValueError as err:
            raise RuntimeError(
                f"Échec d'inversion r* -> r (branche r* < 0) à r* = {r_star:.8e} : {err}"
            ) from err

        eps_plus: float = float(math.exp(v_sol))
        eps_minus: float = float(span - eps_plus)
        r_val: float = float(params.r_plus) - eps_plus
        return r_val, eps_minus, eps_plus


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
    """
    Évalue le potentiel effectif de Schrödinger W(r) en conservant
    analytiquement Delta = -eps_plus * eps_minus.
    """
    a: float = float(params.a)
    M: float = float(params.M)
    delta: float = -float(eps_plus) * float(eps_minus)
    r2_a2: float = float(r**2 + a**2)

    lam: float = float(carter_separation_constant(l, m, a, omega, mu))
    H_r: float = float(r2_a2 * omega - a * m)
    U_kin: float = (H_r**2 - delta * (mu**2 * (r**2) + lam)) / (r2_a2**2)

    V_geom: float = (delta / (r2_a2**4)) * (
        (2.0 * M * r - 2.0 * (a**2)) * r2_a2 + 3.0 * (a**2) * delta
    )
    return float(U_kin - V_geom)


@dataclass
class ScatteringResult:
    """
    Résultats complets et diagnostics de l'intégration radiale inter-horizons.
    """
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
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> ScatteringResult:
    """
    Intègre l'équation radiale de Carter d²psi/dr*² + W(r(r*)) psi = 0 avec la méthode DOP853.
    """
    if r_star_min >= r_star_max:
        raise ValueError(
            f"r_star_min ({r_star_min}) doit être strictement inférieur à r_star_max ({r_star_max})."
        )
    if num_points < 20:
        raise ValueError(f"num_points ({num_points}) doit être >= 20.")
    if mu < 0.0:
        raise ValueError("La masse scalaire mu doit être >= 0.")
    if abs(params.a) >= params.M:
        raise ValueError("Le spin de Kerr doit être sous-extrémal : |a| < M.")

    k_plus: float = float(omega - m * params.omega_H_plus)
    k_minus: float = float(omega - m * params.omega_H_minus)

    # Condition initiale à l'horizon des événements (r* -> -inf) : mode entrant pur
    phase_init: float = -k_plus * r_star_min
    psi0: complex = np.exp(1j * phase_init)
    dpsi0: complex = -1j * k_plus * psi0
    y0: np.ndarray = np.array(
        [psi0.real, psi0.imag, dpsi0.real, dpsi0.imag],
        dtype=np.float64,
    )

    def rhs(r_star_val: float, y_vec: np.ndarray) -> np.ndarray:
        r_val, em, ep = _invert_r_star_offsets(params, float(r_star_val))
        W_val = _potential_from_offsets(
            r_val, em, ep, params, omega, l, m, mu
        )
        return np.array(
            [y_vec[2], y_vec[3], -W_val * y_vec[0], -W_val * y_vec[1]],
            dtype=np.float64,
        )

    r_star_eval: np.ndarray = np.linspace(r_star_min, r_star_max, num_points, dtype=np.float64)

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
        raise RuntimeError(f"Échec de l'intégration radiale DOP853 : {sol.message}")

    psi_arr: np.ndarray = sol.y[0] + 1j * sol.y[1]
    dpsi_arr: np.ndarray = sol.y[2] + 1j * sol.y[3]

    inversions = [
        _invert_r_star_offsets(params, float(rs)) for rs in sol.t
    ]
    r_arr = np.array([item[0] for item in inversions], dtype=np.float64)
    em_arr = np.array([item[1] for item in inversions], dtype=np.float64)
    ep_arr = np.array([item[2] for item in inversions], dtype=np.float64)

    W_arr = np.array([
        _potential_from_offsets(rv, em, ep, params, omega, l, m, mu)
        for rv, em, ep in inversions
    ], dtype=np.float64)

    # Diagnostic du flux conservé par le Wronskien W = Im(psi^* dpsi/dr*)
    wronskian_series: np.ndarray = np.imag(np.conj(psi_arr) * dpsi_arr)
    w_init: float = float(wronskian_series[0])
    w_scale: float = max(abs(w_init), 1e-14)
    wronskian_drift: float = float(
        np.max(np.abs(wronskian_series - w_init)) / w_scale
    )

    rs_end: float = float(sol.t[-1])
    psi_end: complex = complex(psi_arr[-1])
    dpsi_end: complex = complex(dpsi_arr[-1])

    if abs(k_minus) >= K_MINUS_AFFINE_THRESHOLD:
        A_in: complex = (
            0.5
            * (psi_end + 1j * dpsi_end / k_minus)
            * np.exp(+1j * k_minus * rs_end)
        )
        A_out: complex = (
            0.5
            * (psi_end - 1j * dpsi_end / k_minus)
            * np.exp(-1j * k_minus * rs_end)
        )
        refl_ratio: float = (
            float(np.abs(A_out) / np.abs(A_in))
            if abs(A_in) > 1e-30
            else float("nan")
        )
        basis: str = "plane_wave"
    else:
        # Régime quasi-résonant k_- ~ 0 : projection affine locale
        C_1: complex = dpsi_end
        C_0: complex = psi_end - C_1 * rs_end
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
    Calcule Q(r, theta)/m^2 et Omega^2(r, theta) le long de la grille radiale intégrée.
    """
    p = res.params
    r = res.r_grid
    a = float(p.a)
    M = float(p.M)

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
        ], dtype=np.float64)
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
    df_dr = -r * (r2_a2**(-1.5))
    d2f_dr2 = (2.0 * (r**2) - a**2) * (r2_a2**(-2.5))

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


def count_sign_changes(
    arr: np.ndarray,
    atol: float = 1e-12,
) -> int:
    """
    Compte les changements de signe stricts dans un tableau en filtrant le bruit numérique sous atol.
    """
    clean = np.asarray(arr, dtype=np.float64).copy()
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
    et retourne la distance algébrique (r_zero - r_ref).
    """
    r = np.asarray(r_grid, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)

    valid = np.isfinite(r) & np.isfinite(y)
    if np.count_nonzero(valid) < 2:
        return float("nan")

    r = r[valid]
    y = y[valid]

    changes = np.where(np.signbit(y[:-1]) != np.signbit(y[1:]))[0]
    if changes.size == 0:
        return float("nan")

    i = int(changes[0])
    r0, r1 = float(r[i]), float(r[i + 1])
    y0, y1 = float(y[i]), float(y[i + 1])

    if y1 == y0:
        r_zero = 0.5 * (r0 + r1)
    else:
        fraction = -y0 / (y1 - y0)
        fraction = float(np.clip(fraction, 0.0, 1.0))
        r_zero = r0 + fraction * (r1 - r0)

    return float(r_zero - r_ref)


def estimate_cauchy_divergence_slope(
    res: ScatteringResult,
    q_over_m2: Optional[np.ndarray] = None,
    tail_fraction: float = 0.2,
    min_points: int = 20,
    q_floor: float = 1e-14,
) -> Dict[str, float]:
    """
    Ajuste une régression linéaire log-log de |Q|/m^2 en fonction de eps_minus près de r_-.
    """
    if res.eps_minus_grid is None:
        raise ValueError("eps_minus_grid est requis pour estimer la divergence.")
    if not (0.0 < tail_fraction <= 1.0):
        raise ValueError("tail_fraction doit appartenir à ]0, 1].")

    if q_over_m2 is None:
        q_over_m2, _ = compute_conformal_factor_profile(res)

    eps = np.asarray(res.eps_minus_grid, dtype=np.float64)
    qabs = np.abs(np.asarray(q_over_m2, dtype=np.float64))

    if len(qabs) != len(eps):
        raise ValueError("q_over_m2 et eps_minus_grid doivent avoir exactement la même dimension.")

    start = max(0, int(np.floor((1.0 - tail_fraction) * len(eps))))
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
            f"Nombre insuffisant de points asymptotiques valides ({len(x)} < {min_points})."
        )

    lx = np.log(x)
    ly = np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    y_fit = intercept + slope * lx

    ss_res = float(np.sum((ly - y_fit)**2))
    ss_tot = float(np.sum((ly - np.mean(ly))**2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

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
    """
    Calcule l'intégrale cumulée du temps propre effectif bohmien :
        tau_tilde(r*) = int sqrt(max(Omega^2, 0)) dr*
    """
    rs = np.asarray(res.r_star_grid, dtype=np.float64)
    if omega_sq is None:
        _, omega_sq = compute_conformal_factor_profile(res)

    omega_sq = np.asarray(omega_sq, dtype=np.float64)
    if len(rs) != len(omega_sq):
        raise ValueError("r_star_grid et omega_sq doivent avoir la même dimension.")
    if not np.all(np.diff(rs) > 0.0):
        raise ValueError("r_star_grid doit être strictement monotone croissante.")

    integrand = np.sqrt(np.maximum(omega_sq, 0.0))
    increments = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(rs)
    tau_cumulative = np.concatenate(([0.0], np.cumsum(increments)))
    return tau_cumulative, float(tau_cumulative[-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solveur radial de Carter et analyseur conforme de Bohm."
    )
    parser.add_argument("--M", type=float, default=1.0, help="Masse du trou noir")
    parser.add_argument("--a", type=float, default=0.9, help="Paramètre de spin de Kerr")
    parser.add_argument("--omega", type=float, default=0.8, help="Fréquence de l'onde")
    parser.add_argument("--l", type=int, default=1, help="Mode multipolaire l")
    parser.add_argument("--m", type=int, default=1, help="Mode azimutal m")
    parser.add_argument("--mu", type=float, default=0.0, help="Masse scalaire du champ")
    parser.add_argument("--r-star-min", type=float, default=-35.0, help="Borne inférieure r*_min")
    parser.add_argument("--r-star-max", type=float, default=35.0, help="Borne supérieure r*_max")
    parser.add_argument("--num-points", type=int, default=4000, help="Nombre de nœuds radiaux")
    parser.add_argument("--theta", type=float, default=np.pi / 4.0, help="Angle polaire theta")
    parser.add_argument(
        "--include-angular-term",
        action="store_true",
        help="Inclure la projection angulaire complète dans Q",
    )
    parser.add_argument(
        "--hbar-over-m",
        type=float,
        default=1.0,
        help="Facteur hbar/m pour le potentiel quantique",
    )
    parser.add_argument(
        "--tail-fraction",
        type=float,
        default=0.2,
        help="Fraction terminale pour l'ajustement Cauchy",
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

    slope_data = estimate_cauchy_divergence_slope(
        res,
        q_over_m2=q_over_m2,
        tail_fraction=args.tail_fraction,
    )

    _, tau_total = compute_bohmian_proper_time(
        res,
        omega_sq=omega_sq,
    )

    print("=====================================================================")
    print("      Kerr Bohmian Quantum Probe — Diagnostic d'Intégration Radiale   ")
    print("=====================================================================")
    print(res.summary())
    print("-" * 69)
    print(f"  • Plage Q/m²       : [{np.nanmin(q_over_m2):+.6e}, {np.nanmax(q_over_m2):+.6e}]")
    print(f"  • Plage Omega²     : [{np.nanmin(omega_sq):+.6e}, {np.nanmax(omega_sq):+.6e}]")
    print(f"  • Zéros de Omega²  : {count_sign_changes(omega_sq)}")
    print(f"  • Pente Cauchy p   : {slope_data['slope']:+.6f} (R² = {slope_data['r2']:.6f})")
    print(f"  • Fenêtre fit eps  : [{slope_data['eps_min']:.3e}, {slope_data['eps_max']:.3e}]")
    print(f"  • Temps propre tau : {tau_total:.12e}")
    print(f"  • eps_- terminal   : {res.eps_minus_grid[-1]:.6e}")
    print(f"  • eps_+ initial    : {res.eps_plus_grid[0]:.6e}")
    print("=====================================================================")


if __name__ == "__main__":
    main()
