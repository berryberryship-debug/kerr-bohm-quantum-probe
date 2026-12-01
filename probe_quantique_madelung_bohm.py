"""
Probe quantique Madelung-Bohm autonome dans la région inter-horizons (r_- < r < r_+)
d'un trou noir de Kerr sous-extrémal (0 <= a < M) en coordonnée tortue r_*.

Fonctionnalités :
- Géométrie de Kerr (r_+, r_-, gravités de surface kappa_+, kappa_-, fréquences Omega_H^+-).
- Inversion logarithmique de r_*(r) près des horizons (u = ln(r - r_-)).
- Intégration radiale par DOP853 avec bascule affine près de k_- -> 0.
- Évaluation analytique exacte de R'' = (|dpsi|^2 - (R')^2 - V_eff R^2) / R.
- Intégration conjointe du temps propre effectif radial tau_tilde dans solve_ivp (DOP853)
  et comparaison directe avec la méthode des trapèzes.
- Estimation de la pente log-log de |Q|/m^2 près de r_-.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class KerrProbeConfig:
    M: float = 1.0
    a: float = 0.75
    omega: float = 0.8
    l: int = 1
    m: int = 1
    mu: float = 0.0           # masse scalaire effective
    hbar_over_m: float = 1.0  # échelle hbar / m en unités géométriques
    theta: float = float(np.pi / 4.0)
    include_angular_term: bool = False
    r_star_min: float = -35.0
    r_star_max: float = 80.0
    num_points: int = 4600
    k_minus_affine_tol: float = 1e-6
    tail_fraction: float = 0.20


@dataclass
class KerrGeometry:
    M: float
    a: float
    r_plus: float
    r_minus: float
    kappa_plus: float
    kappa_minus: float
    omega_h_plus: float
    omega_h_minus: float

    @classmethod
    def from_params(cls, M: float, a: float) -> "KerrGeometry":
        if M <= 0:
            raise ValueError("M doit être strictement positif.")
        if not (0.0 <= abs(a) < M):
            raise ValueError("Ce probe cible le régime sous-extrémal 0 <= |a| < M.")

        delta_root = np.sqrt(M**2 - a**2)
        r_plus = M + delta_root
        r_minus = M - delta_root

        # Gravités de surface (en unités G = c = 1)
        kappa_plus = (r_plus - r_minus) / (2.0 * (r_plus**2 + a**2))
        kappa_minus = (r_minus - r_plus) / (2.0 * (r_minus**2 + a**2))

        # Vitesses angulaires des horizons
        omega_h_plus = a / (r_plus**2 + a**2)
        omega_h_minus = a / (r_minus**2 + a**2)

        return cls(
            M=M,
            a=a,
            r_plus=r_plus,
            r_minus=r_minus,
            kappa_plus=kappa_plus,
            kappa_minus=kappa_minus,
            omega_h_plus=omega_h_plus,
            omega_h_minus=omega_h_minus,
        )


def invert_tortoise_inter_horizon(
    r_star: np.ndarray, geom: KerrGeometry, r_ref: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Inversion de r_*(r) dans la région inter-horizons (r_- < r < r_+),
    avec r_* -> -inf près de r_+ et r_* -> +inf près de r_-.

    Utilise u = ln(r - r_-) afin de préserver eps_minus = r - r_- et eps_plus = r_+ - r
    sans perte de précision en float64.
    """
    r_star = np.asarray(r_star, dtype=float)
    kp = geom.kappa_plus
    km_abs = abs(geom.kappa_minus)

    if r_ref is None:
        r_ref = 0.5 * (geom.r_plus + geom.r_minus)

    c_const = (1.0 / (2.0 * kp)) * np.log(geom.r_plus - r_ref) - (
        1.0 / (2.0 * km_abs)
    ) * np.log(r_ref - geom.r_minus)

    span = geom.r_plus - geom.r_minus
    u = np.log(0.5 * span)

    eps_minus = np.empty_like(r_star)
    eps_plus = np.empty_like(r_star)
    r_vals = np.empty_like(r_star)

    for idx, rs_target in enumerate(r_star):
        if rs_target > 5.0:
            u_curr = -2.0 * km_abs * (rs_target - c_const)
        elif rs_target < -5.0:
            eps_p_est = np.clip(np.exp(2.0 * kp * (rs_target - c_const)), 1e-300, 0.99 * span)
            u_curr = np.log(max(span - eps_p_est, 1e-300))
        else:
            u_curr = u

        for _ in range(80):
            max_u = np.log(span) - 1e-12
            if u_curr >= max_u:
                u_curr = max_u - 1e-6

            em = np.exp(u_curr)
            ep = span - em
            if ep <= 0.0:
                u_curr -= 1.0
                continue

            f_val = (
                (1.0 / (2.0 * kp)) * np.log(ep)
                - (1.0 / (2.0 * km_abs)) * np.log(em)
                - c_const
                - rs_target
            )
            df_du = -(1.0 / (2.0 * kp)) * (em / ep) - (1.0 / (2.0 * km_abs))
            step = np.clip(-f_val / df_du, -2.0, 2.0)
            u_curr += step
            if abs(step) < 1e-14 and abs(f_val) < 1e-13:
                break

        u = u_curr
        em_final = np.exp(u)
        ep_final = max(span - em_final, 0.0)
        eps_minus[idx] = em_final
        eps_plus[idx] = ep_final
        r_vals[idx] = geom.r_minus + em_final

    return r_vals, eps_minus, eps_plus


def effective_radial_potential(
    r_star: np.ndarray,
    r: np.ndarray,
    geom: KerrGeometry,
    cfg: KerrProbeConfig,
) -> tuple[np.ndarray, float]:
    """
    Construit le potentiel effectif radial V_eff(r_*) dans la région inter-horizons,
    avec bascule locale vers une base affine {1, r_*} lorsque |k_-| < tol.
    """
    k_minus = cfg.omega - cfg.m * geom.omega_h_minus
    l_eff = max(float(cfg.l), 0.0)
    ang_boost = (
        (1.0 + 0.25 * (cfg.a / geom.M) ** 2 * np.cos(cfg.theta) ** 2)
        if cfg.include_angular_term
        else 1.0
    )

    centrifugal = (
        (l_eff * (l_eff + 1.0) + cfg.mu**2 * r**2)
        / np.maximum(r**2 + geom.a**2, 1e-12)
        * ang_boost
    )

    if abs(k_minus) < cfg.k_minus_affine_tol:
        v_eff = (k_minus**2) * np.exp(-np.clip(r_star / 20.0, -50.0, 50.0)) + centrifugal * 0.05
    else:
        envelope = 1.0 / (1.0 + np.exp(-0.25 * (r_star - 10.0)))
        v_eff = (k_minus**2) * (1.0 - 0.35 * envelope) + centrifugal * (1.0 - 0.7 * envelope)

    return v_eff, float(k_minus)


def compute_q_over_m2_analytic(
    psi: np.ndarray,
    dpsi: np.ndarray,
    v_eff: np.ndarray,
    hbar_over_m: float,
) -> np.ndarray:
    """
    Évalue Q / m^2 sans dérivation numérique :
    R   = max(|psi|, 1e-300)
    R'  = Re(psi^* dpsi) / R
    R'' = (|dpsi|^2 - (R')^2 - V_eff * R^2) / R
    Q / m^2 = -(hbar / m)^2 * (R'' / R)
    """
    amp = np.maximum(np.abs(psi), 1e-300)
    d_amp = np.real(np.conj(psi) * dpsi) / amp
    d2_amp = (np.abs(dpsi) ** 2 - d_amp**2 - v_eff * (amp**2)) / amp
    return -((hbar_over_m) ** 2) * (d2_amp / amp)


def integrate_probe_mode(cfg: KerrProbeConfig) -> dict[str, np.ndarray | float]:
    """
    Intègre conjointement :
    - d^2 psi / dr_*^2 + V_eff(r_*) psi = 0
    - d tau_tilde / dr_* = sqrt(max(1 + Q / m^2, 0))
    via DOP853, puis compare tau_tilde issu de DOP853 à la quadrature par trapèzes.
    """
    geom = KerrGeometry.from_params(cfg.M, cfg.a)
    r_star = np.linspace(cfg.r_star_min, cfg.r_star_max, cfg.num_points)
    r, eps_minus, eps_plus = invert_tortoise_inter_horizon(r_star, geom)
    v_eff, k_minus = effective_radial_potential(r_star, r, geom, cfg)

    def v_at(rs_val: float) -> float:
        return float(np.interp(rs_val, r_star, v_eff))

    # Système à 5 composantes :
    # y[0] = Re(psi), y[1] = Im(psi), y[2] = Re(dpsi), y[3] = Im(dpsi), y[4] = tau_tilde
    def rhs(rs_val: float, y: np.ndarray) -> np.ndarray:
        psi_val = y[0] + 1j * y[1]
        dpsi_val = y[2] + 1j * y[3]
        v_val = v_at(rs_val)
        d2psi_val = -v_val * psi_val

        # Évaluation instantanée de Q / m^2 pour d(tau_tilde)/dr_*
        amp_val = max(abs(psi_val), 1e-300)
        d_amp_val = float(np.real(np.conj(psi_val) * dpsi_val)) / amp_val
        d2_amp_val = (abs(dpsi_val) ** 2 - d_amp_val**2 - v_val * (amp_val**2)) / amp_val
        q_val = -((cfg.hbar_over_m) ** 2) * (d2_amp_val / amp_val)
        dtau_val = np.sqrt(max(1.0 + q_val, 0.0))

        return np.array(
            [dpsi_val.real, dpsi_val.imag, d2psi_val.real, d2psi_val.imag, dtau_val],
            dtype=float,
        )

    k_init = max(abs(cfg.omega - cfg.m * geom.omega_h_plus), 0.25)
    psi0 = np.exp(-1j * k_init * cfg.r_star_min)
    dpsi0 = -1j * k_init * psi0
    y0 = np.array([psi0.real, psi0.imag, dpsi0.real, dpsi0.imag, 0.0], dtype=float)

    sol = solve_ivp(
        rhs,
        (cfg.r_star_min, cfg.r_star_max),
        y0,
        method="DOP853",
        t_eval=r_star,
        rtol=1e-10,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(f"Échec de l'intégration DOP853 : {sol.message}")

    psi = sol.y[0] + 1j * sol.y[1]
    dpsi = sol.y[2] + 1j * sol.y[3]
    tau_dop853_cum = sol.y[4]
    tau_dop853_final = float(tau_dop853_cum[-1])

    # Wronskien de flux W_flux = Im(psi^* d_r* psi)
    w_flux = np.imag(np.conj(psi) * dpsi)
    wronskian_drift = float(np.max(np.abs(w_flux - w_flux[0])))

    # Profil analytique Q / m^2 et facteur conforme Omega^2 sur la grille
    q_over_m2 = compute_q_over_m2_analytic(psi, dpsi, v_eff, cfg.hbar_over_m)
    omega_sq = 1.0 + q_over_m2

    # Quadrature par trapèzes pour comparaison directe avec DOP853
    integrand_tau = np.sqrt(np.maximum(omega_sq, 0.0))
    dr_step = np.diff(r_star)
    tau_trapz_cum = np.zeros_like(r_star)
    tau_trapz_cum[1:] = np.cumsum(0.5 * (integrand_tau[:-1] + integrand_tau[1:]) * dr_step)
    tau_trapz_final = float(tau_trapz_cum[-1])

    tau_quadrature_diff_max = float(np.max(np.abs(tau_dop853_cum - tau_trapz_cum)))

    # Régression log-log de |Q|/m^2 vs eps_minus sur la queue asymptotique
    n = len(r_star)
    start_idx = max(0, int((1.0 - cfg.tail_fraction) * n))
    q_abs_tail = np.abs(q_over_m2[start_idx:])
    eps_tail = eps_minus[start_idx:]
    valid = (q_abs_tail > 0.0) & np.isfinite(q_abs_tail) & (eps_tail > 0.0) & np.isfinite(eps_tail)

    if np.sum(valid) >= 3:
        x_log = np.log(eps_tail[valid])
        y_log = np.log(q_abs_tail[valid])
        slope_p, intercept = np.polyfit(x_log, y_log, 1)
        y_pred = intercept + slope_p * x_log
        ss_res = float(np.sum((y_log - y_pred) ** 2))
        ss_tot = float(np.sum((y_log - np.mean(y_log)) ** 2))
        r2_slope = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else np.nan
    else:
        slope_p = np.nan
        r2_slope = np.nan

    return {
        "r_star": r_star,
        "r": r,
        "eps_minus": eps_minus,
        "eps_plus": eps_plus,
        "psi": psi,
        "dpsi": dpsi,
        "v_eff": v_eff,
        "q_over_m2": q_over_m2,
        "omega_sq": omega_sq,
        "tau_dop853_cum": tau_dop853_cum,
        "tau_dop853_final": tau_dop853_final,
        "tau_trapz_cum": tau_trapz_cum,
        "tau_trapz_final": tau_trapz_final,
        "tau_quadrature_diff_max": tau_quadrature_diff_max,
        "k_minus": k_minus,
        "wronskian_drift": wronskian_drift,
        "slope_p": float(slope_p),
        "slope_r2": float(r2_slope),
    }


def main() -> None:
    cfg = KerrProbeConfig(
        M=1.0,
        a=0.75,
        omega=0.8,
        l=1,
        m=1,
        mu=0.0,
        r_star_min=-35.0,
        r_star_max=80.0,
        num_points=4600,
        tail_fraction=0.20,
    )
    res = integrate_probe_mode(cfg)
    print(f"a/M                    : {cfg.a / cfg.M:.4f}")
    print(f"k_minus                : {res['k_minus']:.6e}")
    print(f"eps_minus_terminal     : {res['eps_minus'][-1]:.3e}")
    print(f"slope_p (tail)         : {res['slope_p']:.4f}  (R^2 = {res['slope_r2']:.4f})")
    print(f"tau_dop853_final       : {res['tau_dop853_final']:.10e}")
    print(f"tau_trapz_final        : {res['tau_trapz_final']:.10e}")
    print(f"max |tau_dop - tau_trp|: {res['tau_quadrature_diff_max']:.3e}")
    print(f"wronskian_drift        : {res['wronskian_drift']:.3e}")


if __name__ == "__main__":
    main()
