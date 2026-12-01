"""
Diagnostic de sensibilité numérique de la pente log-log (p) et du temps propre
effectif radial (tau_tilde) près de l'horizon interne (r -> r_-) dans
kerr-bohm-quantum-probe.

À placer à la racine du dépôt (à côté de kerr_radial.py et integrate_modes.py).
"""

from __future__ import annotations

import csv
import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np

from integrate_modes import (
    compute_bohmian_proper_time,
    compute_conformal_factor_profile,
    estimate_cauchy_divergence_slope,
    integrate_carter_radial,
)


@dataclass(frozen=True)
class DiagnosticConfig:
    M: float = 1.0
    a_over_M_list: tuple[float, ...] = (0.5, 0.9, 0.99)
    omega: float = 0.8
    l: int = 1
    m: int = 1
    mu: float = 0.0
    r_star_min: float = -35.0
    r_star_max_list: tuple[float, ...] = (35.0, 100.0, 200.0, 400.0)
    tail_fractions: tuple[float, ...] = (0.05, 0.10, 0.20)
    include_angular_options: tuple[bool, ...] = (False, True)
    theta: float = float(np.pi / 4.0)
    hbar_over_m: float = 1.0
    points_per_unit_r_star: int = 40
    output_csv: str = "sensitivity_tau_slope_report.csv"


def _call_with_accepted_kwargs(func: Any, *args: Any, **candidate_kwargs: Any) -> Any:
    """Filtre les arguments nommés selon la signature réelle de `func`."""
    sig = inspect.signature(func)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return func(*args, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return func(*args, **filtered)


def _extract_field(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    """Extrait un champ depuis un dict, un objet ou un tuple."""
    if isinstance(obj, dict):
        for name in names:
            if name in obj:
                return obj[name]
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _fit_tau_growth_law(r_star: np.ndarray, tau_cum: np.ndarray, tail_fraction: float) -> dict[str, Any]:
    """
    Ajuste la croissance de tau_tilde(r_*) sur la fenêtre finale pour distinguer :
    - saturation (tau ~ const, typique si Omega^2 <= 0)
    - croissance linéaire (tau ~ c * r_*, typique si Omega^2 -> const > 0)
    - croissance exponentielle (tau ~ A * exp(alpha * r_*), typique si Omega^2 ~ eps_-^-1 > 0)
    """
    n = len(r_star)
    start = max(0, int((1.0 - tail_fraction) * n))
    rs = np.asarray(r_star[start:], dtype=float)
    tc = np.asarray(tau_cum[start:], dtype=float)

    if len(rs) < 5:
        return {"regime": "insufficient_points", "r2_linear": np.nan, "r2_exp": np.nan}

    dtau = np.ptp(tc)
    if dtau < 1e-12:
        return {"regime": "saturated_zero_integrand", "r2_linear": 1.0, "r2_exp": np.nan}

    # 1. Ajustement linéaire : tau(r_*) = a + b * r_*
    slope_lin, intercept_lin = np.polyfit(rs, tc, 1)
    pred_lin = intercept_lin + slope_lin * rs
    ss_res_lin = float(np.sum((tc - pred_lin) ** 2))
    ss_tot_lin = float(np.sum((tc - np.mean(tc)) ** 2))
    r2_lin = 1.0 - ss_res_lin / ss_tot_lin if ss_tot_lin > 0 else np.nan

    # 2. Ajustement exponentiel : log(tau) = a + b * r_* (si tau > 0)
    mask_pos = tc > 0
    r2_exp = np.nan
    exp_rate = np.nan
    if np.sum(mask_pos) >= 5:
        log_tc = np.log(tc[mask_pos])
        rs_pos = rs[mask_pos]
        exp_rate, intercept_exp = np.polyfit(rs_pos, log_tc, 1)
        pred_exp = intercept_exp + exp_rate * rs_pos
        ss_res_exp = float(np.sum((log_tc - pred_exp) ** 2))
        ss_tot_exp = float(np.sum((log_tc - np.mean(log_tc)) ** 2))
        r2_exp = 1.0 - ss_res_exp / ss_tot_exp if ss_tot_exp > 0 else np.nan

    if np.isfinite(r2_exp) and exp_rate > 1e-3 and r2_exp > r2_lin + 1e-4:
        regime = "exponential_growth"
    elif r2_lin >= 0.99:
        regime = "linear_growth"
    else:
        regime = "transitional_or_curved"

    return {
        "regime": regime,
        "r2_linear": r2_lin,
        "r2_exp": r2_exp,
        "exp_rate": exp_rate,
    }


def run_single_point(
    cfg: DiagnosticConfig,
    a_over_M: float,
    r_star_max: float,
    tail_fraction: float,
    include_angular_term: bool,
) -> dict[str, Any]:
    a = a_over_M * cfg.M
    num_points = int(cfg.points_per_unit_r_star * (r_star_max - cfg.r_star_min))

    common_kwargs = {
        "M": cfg.M,
        "a": a,
        "omega": cfg.omega,
        "l": cfg.l,
        "m": cfg.m,
        "mu": cfg.mu,
        "r_star_min": cfg.r_star_min,
        "r_star_max": r_star_max,
        "num_points": num_points,
        "theta": cfg.theta,
        "include_angular_term": include_angular_term,
        "hbar_over_m": cfg.hbar_over_m,
        "tail_fraction": tail_fraction,
    }

    # 1. Intégration radiale de Carter
    rad_res = _call_with_accepted_kwargs(integrate_carter_radial, **common_kwargs)
    r_star = np.asarray(_extract_field(rad_res, ("r_star", "r_tortoise")), dtype=float)
    eps_minus = np.asarray(_extract_field(rad_res, ("eps_minus", "epsilon_minus")), dtype=float)
    wronskian_drift = _extract_field(rad_res, ("wronskian_drift",), np.nan)
    k_minus = _extract_field(rad_res, ("k_minus",), np.nan)

    # 2. Profil du facteur conforme Omega^2 = 1 + Q / m^2
    conf_res = _call_with_accepted_kwargs(
        compute_conformal_factor_profile,
        rad_res,
        radial_result=rad_res,
        **common_kwargs,
    )
    q_over_m2 = _extract_field(conf_res, ("Q_over_m2", "q_over_m2", "Q"), None)
    omega_sq = _extract_field(conf_res, ("omega_sq", "Omega2", "conformal_factor"), None)

    # 3. Estimation de la pente log-log près de l'horizon interne
    slope_res = _call_with_accepted_kwargs(
        estimate_cauchy_divergence_slope,
        conf_res,
        profile=conf_res,
        eps_minus=eps_minus,
        Q_over_m2=q_over_m2,
        **common_kwargs,
    )
    if isinstance(slope_res, tuple):
        slope_p = float(slope_res[0])
        r2_slope = float(slope_res[1]) if len(slope_res) > 1 else np.nan
    elif isinstance(slope_res, (float, np.floating)):
        slope_p = float(slope_res)
        r2_slope = np.nan
    else:
        slope_p = float(_extract_field(slope_res, ("slope", "p", "divergence_slope"), np.nan))
        r2_slope = float(_extract_field(slope_res, ("r_squared", "r2", "R2"), np.nan))

    # 4. Temps propre effectif radial tau_tilde
    tau_res = _call_with_accepted_kwargs(
        compute_bohmian_proper_time,
        conf_res,
        profile=conf_res,
        r_star=r_star,
        omega_sq=omega_sq,
        **common_kwargs,
    )
    if isinstance(tau_res, tuple):
        tau_cum = np.asarray(tau_res[0], dtype=float)
        tau_final = float(tau_res[1]) if len(tau_res) > 1 else float(tau_cum[-1])
    elif isinstance(tau_res, np.ndarray):
        tau_cum = tau_res
        tau_final = float(tau_cum[-1])
    elif isinstance(tau_res, (float, np.floating)):
        tau_cum = np.array([], dtype=float)
        tau_final = float(tau_res)
    else:
        tau_cum_raw = _extract_field(tau_res, ("cumulative", "tau_cumulative", "tau_profile"), None)
        tau_cum = np.asarray(tau_cum_raw, dtype=float) if tau_cum_raw is not None else np.array([], dtype=float)
        tau_final = float(
            _extract_field(
                tau_res,
                ("final", "tau_final", "proper_time", "total_proper_time"),
                tau_cum[-1] if len(tau_cum) > 0 else np.nan,
            )
        )

    # Diagnostic de croissance asymptotique sur tau_cum
    if len(tau_cum) == len(r_star) and len(r_star) > 0:
        growth_diag = _fit_tau_growth_law(r_star, tau_cum, tail_fraction)
    else:
        growth_diag = {"regime": "no_cumulative_array", "r2_linear": np.nan, "r2_exp": np.nan}

    frac_positive_omega2 = (
        float(np.mean(np.asarray(omega_sq, dtype=float) > 0.0))
        if omega_sq is not None
        else np.nan
    )

    return {
        "a_over_M": a_over_M,
        "k_minus": float(k_minus) if k_minus is not None else np.nan,
        "r_star_max": r_star_max,
        "tail_fraction": tail_fraction,
        "include_angular_term": include_angular_term,
        "eps_minus_terminal": float(eps_minus[-1]) if len(eps_minus) > 0 else np.nan,
        "slope_p": slope_p,
        "slope_r2": r2_slope,
        "tau_final": tau_final,
        "tau_growth_regime": growth_diag["regime"],
        "tau_r2_linear": growth_diag["r2_linear"],
        "tau_r2_exp": growth_diag["r2_exp"],
        "frac_omega2_gt_0": frac_positive_omega2,
        "wronskian_drift": float(wronskian_drift) if wronskian_drift is not None else np.nan,
    }


def main() -> None:
    cfg = DiagnosticConfig()
    rows: list[dict[str, Any]] = []

    for a_over_M in cfg.a_over_M_list:
        for include_ang in cfg.include_angular_options:
            for r_star_max in cfg.r_star_max_list:
                for tail_frac in cfg.tail_fractions:
                    row = run_single_point(
                        cfg=cfg,
                        a_over_M=a_over_M,
                        r_star_max=r_star_max,
                        tail_fraction=tail_frac,
                        include_angular_term=include_ang,
                    )
                    rows.append(row)

    # Export CSV complet
    if rows:
        with open(cfg.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Affichage synthétique et calcul de dérive entre fenêtre et tail_fraction
    header = (
        f"{'a/M':>4} | {'ang':>5} | {'r*_max':>6} | {'tail':>5} | "
        f"{'eps_min':>9} | {'p':>8} | {'R2_p':>6} | {'tau_fin':>11} | "
        f"{'regime_tau':>24} | {'W_drift':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['a_over_M']:4.2f} | {str(r['include_angular_term']):>5} | "
            f"{r['r_star_max']:6.0f} | {r['tail_fraction']:5.2f} | "
            f"{r['eps_minus_terminal']:9.2e} | {r['slope_p']:8.4f} | "
            f"{r['slope_r2']:6.4f} | {r['tau_final']:11.4e} | "
            f"{r['tau_growth_regime']:>24} | {r['wronskian_drift']:8.1e}"
        )

    print(f"\nRapport CSV écrit dans : {cfg.output_csv}")


if __name__ == "__main__":
    main()
