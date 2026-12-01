
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
audit_sensitivity_tau_slope.py
==============================

Version : 1.0.0

Diagnostic de sensibilité numérique de :

1. La pente log-log p de |Q|/m² en fonction de eps_minus.
2. L'intégrale de temps propre effectif radial tau_tilde.
3. La dépendance de ces observables à r_star_max.
4. La dépendance de la pente à tail_fraction.
5. L'effet de include_angular_term.
6. La dérive du Wronskien et la précision de l'inversion radiale.

Compatibilité
-------------
Ce script est raccordé aux interfaces réelles de integrate_modes.py :

    integrate_carter_radial(
        params: KerrParameters,
        omega,
        l,
        m,
        mu,
        r_star_min,
        r_star_max,
        num_points,
        rtol,
        atol,
    )

    compute_conformal_factor_profile(
        res,
        theta,
        hbar_over_m,
        include_angular_term,
    ) -> (Q_over_m2, omega_sq)

    estimate_cauchy_divergence_slope(
        res,
        q_over_m2,
        tail_fraction,
        min_points,
        q_floor,
    ) -> dict

    compute_bohmian_proper_time(
        res,
        omega_sq,
    ) -> (tau_cumulative, tau_final)

Les paramètres M et a sont transmis au moyen de KerrParameters.
Les paramètres angulaires ne sont pas transmis à l'intégrateur radial.
Le profil conforme est retourné sous forme d'un tuple de deux tableaux.

Optimisation
------------
L'intégration radiale ne dépend ni de tail_fraction ni de
include_angular_term.

Pour chaque couple (a/M, r_star_max), une seule intégration radiale
est donc effectuée. Les profils conformes et les ajustements sont
ensuite calculés à partir du résultat réutilisé.

Limites d'interprétation
------------------------
- Une pente log-log stable ne démontre pas à elle seule une loi
  asymptotique physique.
- Un R² élevé ne garantit pas que la fenêtre ajustée soit réellement
  asymptotique.
- Le diagnostic de croissance de tau est descriptif.
- Les R² des ajustements linéaire et exponentiel sont calculés dans
  des espaces différents : ils ne doivent pas être comparés comme
  s'il s'agissait de scores directement équivalents.
- La quadrature de tau utilise la règle des trapèzes telle que définie
  dans compute_bohmian_proper_time().
- Le calcul du facteur conforme conserve les conventions du modèle
  implémentées dans integrate_modes.py.
- Ce protocole contrôle la stabilité numérique, pas la validité
  physique de la construction bohmienne.

Sortie
------
sensitivity_tau_slope_report.csv

Le CSV conserve une ligne par configuration complète, y compris
lorsqu'une étape de calcul échoue. Le champ status permet de
distinguer les calculs réussis des échecs.

Dépendances
-----------
numpy
scipy
kerr_radial.py
integrate_modes.py
"""

from __future__ import annotations

import csv
import math
import traceback

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from kerr_radial import KerrParameters

from integrate_modes import (
    ScatteringResult,
    integrate_carter_radial,
    compute_conformal_factor_profile,
    estimate_cauchy_divergence_slope,
    compute_bohmian_proper_time,
)


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass(frozen=True)
class DiagnosticConfig:
    """
    Configuration centrale de l'expérience.

    Les valeurs par défaut reprennent le protocole demandé.
    """

    M: float = 1.0

    a_over_M_list: tuple[float, ...] = (
        0.5,
        0.9,
        0.99,
    )

    omega: float = 0.8
    l: int = 1
    m: int = 1
    mu: float = 0.0

    r_star_min: float = -35.0

    r_star_max_list: tuple[float, ...] = (
        35.0,
        100.0,
        200.0,
        400.0,
    )

    tail_fractions: tuple[float, ...] = (
        0.05,
        0.10,
        0.20,
    )

    include_angular_options: tuple[bool, ...] = (
        False,
        True,
    )

    theta: float = float(np.pi / 4.0)

    hbar_over_m: float = 1.0

    points_per_unit_r_star: int = 40

    rtol: float = 1e-11
    atol: float = 1e-13

    min_slope_points: int = 20
    q_floor: float = 1e-14

    output_csv: str = "sensitivity_tau_slope_report.csv"


# ============================================================================
# VALIDATION
# ============================================================================

def _finite_float(value: Any, name: str) -> float:
    """Valide une valeur numérique finie."""

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            f"{name} doit être une valeur numérique."
        ) from exc

    if not np.isfinite(result):
        raise ValueError(
            f"{name} doit être fini."
        )

    return result


def _validate_config(cfg: DiagnosticConfig) -> None:
    """Vérifie la cohérence de la configuration."""

    if not isinstance(cfg, DiagnosticConfig):
        raise TypeError(
            "cfg doit être une instance de DiagnosticConfig."
        )

    M = _finite_float(cfg.M, "M")

    if M <= 0.0:
        raise ValueError("M doit être strictement positif.")

    omega = _finite_float(cfg.omega, "omega")
    mu = _finite_float(cfg.mu, "mu")

    if mu < 0.0:
        raise ValueError("mu doit être positif ou nul.")

    if isinstance(cfg.l, bool) or not isinstance(cfg.l, int):
        raise TypeError("l doit être un entier.")

    if isinstance(cfg.m, bool) or not isinstance(cfg.m, int):
        raise TypeError("m doit être un entier.")

    if cfg.l < 0 or abs(cfg.m) > cfg.l:
        raise ValueError(
            "Les modes doivent satisfaire l >= 0 et |m| <= l."
        )

    if not cfg.a_over_M_list:
        raise ValueError("a_over_M_list ne peut pas être vide.")

    for spin in cfg.a_over_M_list:
        spin = _finite_float(spin, "a_over_M")

        if not (0.0 < spin < 1.0):
            raise ValueError(
                "Chaque rapport a/M doit satisfaire 0 < a/M < 1."
            )

    if not cfg.r_star_max_list:
        raise ValueError("r_star_max_list ne peut pas être vide.")

    r_min = _finite_float(
        cfg.r_star_min,
        "r_star_min",
    )

    for r_max in cfg.r_star_max_list:
        r_max = _finite_float(
            r_max,
            "r_star_max",
        )

        if r_max <= r_min:
            raise ValueError(
                "Chaque r_star_max doit être supérieur à r_star_min."
            )

    if not cfg.tail_fractions:
        raise ValueError("tail_fractions ne peut pas être vide.")

    for fraction in cfg.tail_fractions:
        fraction = _finite_float(
            fraction,
            "tail_fraction",
        )

        if not (0.0 < fraction <= 1.0):
            raise ValueError(
                "Chaque tail_fraction doit appartenir à ]0, 1]."
            )

    if not cfg.include_angular_options:
        raise ValueError(
            "include_angular_options ne peut pas être vide."
        )

    if any(
        not isinstance(value, (bool, np.bool_))
        for value in cfg.include_angular_options
    ):
        raise TypeError(
            "include_angular_options doit contenir des booléens."
        )

    theta = _finite_float(cfg.theta, "theta")

    if not (0.0 <= theta <= np.pi):
        raise ValueError(
            "theta doit appartenir à [0, pi]."
        )

    hbar_over_m = _finite_float(
        cfg.hbar_over_m,
        "hbar_over_m",
    )

    if hbar_over_m < 0.0:
        raise ValueError(
            "hbar_over_m doit être positif ou nul."
        )

    if (
        isinstance(cfg.points_per_unit_r_star, bool)
        or not isinstance(cfg.points_per_unit_r_star, int)
        or cfg.points_per_unit_r_star < 1
    ):
        raise ValueError(
            "points_per_unit_r_star doit être un entier positif."
        )

    if cfg.min_slope_points < 2:
        raise ValueError(
            "min_slope_points doit être au moins égal à 2."
        )

    if cfg.q_floor < 0.0:
        raise ValueError(
            "q_floor doit être positif ou nul."
        )

    if cfg.rtol <= 0.0 or cfg.atol <= 0.0:
        raise ValueError(
            "rtol et atol doivent être strictement positifs."
        )


# ============================================================================
# EXTRACTION ET CONTRÔLE DES PROFILS
# ============================================================================

def _as_float_array(
    value: Any,
    name: str,
) -> np.ndarray:
    """Convertit un profil en tableau float64 unidimensionnel."""

    if value is None:
        raise ValueError(
            f"Le profil {name} est absent."
        )

    result = np.asarray(
        value,
        dtype=np.float64,
    )

    if result.ndim != 1:
        raise ValueError(
            f"Le profil {name} doit être unidimensionnel."
        )

    return result


def _validate_profile_lengths(
    res: ScatteringResult,
    q_over_m2: np.ndarray,
    omega_sq: np.ndarray,
) -> None:
    """Vérifie la correspondance des profils."""

    n = len(res.r_star_grid)

    if len(res.r_grid) != n:
        raise ValueError(
            "r_grid et r_star_grid ont des longueurs différentes."
        )

    if res.eps_minus_grid is None:
        raise ValueError(
            "eps_minus_grid est absent du résultat radial."
        )

    if len(res.eps_minus_grid) != n:
        raise ValueError(
            "eps_minus_grid et r_star_grid ont des longueurs différentes."
        )

    if len(q_over_m2) != n:
        raise ValueError(
            "Q_over_m2 et r_star_grid ont des longueurs différentes."
        )

    if len(omega_sq) != n:
        raise ValueError(
            "omega_sq et r_star_grid ont des longueurs différentes."
        )


# ============================================================================
# DIAGNOSTIC DE CROISSANCE DE TAU
# ============================================================================

def _linear_fit(
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    """Ajustement linéaire avec R²."""

    if len(x) < 2:
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "r2": float("nan"),
        }

    slope, intercept = np.polyfit(
        x,
        y,
        1,
    )

    prediction = intercept + slope * x

    ss_res = float(
        np.sum((y - prediction) ** 2)
    )

    ss_tot = float(
        np.sum((y - np.mean(y)) ** 2)
    )

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0.0
        else float("nan")
    )

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
    }


def _fit_tau_growth_law(
    r_star: np.ndarray,
    tau_cumulative: np.ndarray,
    tail_fraction: float,
) -> dict[str, Any]:
    """
    Examine la croissance terminale de tau_tilde(r_*).

    Deux descriptions indépendantes sont calculées :

    A. Ajustement linéaire de tau en fonction de r_*.

    B. Ajustement exponentiel descriptif sur le logarithme de
       l'accroissement de tau par rapport au début de la fenêtre.

    Le second ajustement utilise :

        log(tau(r*) - tau(r*_début))

    Cette soustraction permet de réduire l'effet de la constante
    d'intégration dans le cas d'une croissance exponentielle.

    Attention :
    Les deux R² sont calculés dans des espaces différents.
    Ils ne constituent pas des scores directement comparables.
    """

    r_star = _as_float_array(
        r_star,
        "r_star",
    )

    tau = _as_float_array(
        tau_cumulative,
        "tau_cumulative",
    )

    if len(r_star) != len(tau):
        raise ValueError(
            "r_star et tau_cumulative doivent avoir la même longueur."
        )

    if len(r_star) < 5:
        return {
            "regime": "insufficient_points",
            "r2_linear": float("nan"),
            "r2_exp_log_increment": float("nan"),
            "linear_slope": float("nan"),
            "exp_rate": float("nan"),
            "n_points": int(len(r_star)),
        }

    if not np.all(np.isfinite(r_star)):
        raise FloatingPointError(
            "r_star contient des valeurs non finies."
        )

    if not np.all(np.isfinite(tau)):
        raise FloatingPointError(
            "tau_cumulative contient des valeurs non finies."
        )

    if not (0.0 < tail_fraction <= 1.0):
        raise ValueError(
            "tail_fraction doit appartenir à ]0, 1]."
        )

    start = max(
        0,
        int(np.floor((1.0 - tail_fraction) * len(r_star))),
    )

    rs = r_star[start:]
    tc = tau[start:]

    if len(rs) < 5:
        return {
            "regime": "insufficient_tail_points",
            "r2_linear": float("nan"),
            "r2_exp_log_increment": float("nan"),
            "linear_slope": float("nan"),
            "exp_rate": float("nan"),
            "n_points": int(len(rs)),
        }

    # ------------------------------------------------------------
    # Vérification de la croissance cumulée.
    # ------------------------------------------------------------

    tau_range = float(np.ptp(tc))

    tau_scale = max(
        1.0,
        float(np.max(np.abs(tc))),
    )

    if tau_range <= 1e-12 * tau_scale:
        return {
            "regime": "saturated_or_nearly_constant",
            "r2_linear": float("nan"),
            "r2_exp_log_increment": float("nan"),
            "linear_slope": 0.0,
            "exp_rate": float("nan"),
            "n_points": int(len(rs)),
        }

    # ------------------------------------------------------------
    # Ajustement linéaire.
    # ------------------------------------------------------------

    linear = _linear_fit(
        rs,
        tc,
    )

    # ------------------------------------------------------------
    # Ajustement exponentiel sur l'accroissement de tau.
    # ------------------------------------------------------------

    increment = tc - tc[0]

    mask = (
        np.isfinite(increment)
        & (increment > 0.0)
        & np.isfinite(rs)
    )

    exp_rate = float("nan")
    r2_exp = float("nan")

    if np.count_nonzero(mask) >= 5:
        log_increment = np.log(
            increment[mask]
        )

        exp_fit = _linear_fit(
            rs[mask],
            log_increment,
        )

        exp_rate = exp_fit["slope"]
        r2_exp = exp_fit["r2"]

    # ------------------------------------------------------------
    # Classification descriptive.
    #
    # Cette classification ne constitue pas une sélection
    # statistique formelle entre modèles.
    # ------------------------------------------------------------

    if (
        np.isfinite(r2_exp)
        and np.isfinite(exp_rate)
        and exp_rate > 0.0
        and r2_exp >= 0.99
    ):
        regime = "exponential_candidate"

    elif (
        np.isfinite(linear["r2"])
        and linear["r2"] >= 0.99
    ):
        regime = "linear_candidate"

    else:
        regime = "transitional_or_curved"

    return {
        "regime": regime,
        "r2_linear": linear["r2"],
        "r2_exp_log_increment": r2_exp,
        "linear_slope": linear["slope"],
        "exp_rate": exp_rate,
        "n_points": int(len(rs)),
    }


# ============================================================================
# PROFIL CONFORME
# ============================================================================

def _compute_profiles(
    res: ScatteringResult,
    cfg: DiagnosticConfig,
    include_angular_term: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Appelle l'interface réelle de compute_conformal_factor_profile.

    La fonction retourne exactement :

        Q_over_m2, omega_sq
    """

    result = compute_conformal_factor_profile(
        res,
        theta=cfg.theta,
        hbar_over_m=cfg.hbar_over_m,
        include_angular_term=include_angular_term,
    )

    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError(
            "compute_conformal_factor_profile doit retourner "
            "(Q_over_m2, omega_sq)."
        )

    q_over_m2 = _as_float_array(
        result[0],
        "Q_over_m2",
    )

    omega_sq = _as_float_array(
        result[1],
        "omega_sq",
    )

    _validate_profile_lengths(
        res,
        q_over_m2,
        omega_sq,
    )

    return q_over_m2, omega_sq


# ============================================================================
# AJUSTEMENT DE LA PENTE
# ============================================================================

def _estimate_slope(
    res: ScatteringResult,
    q_over_m2: np.ndarray,
    tail_fraction: float,
    cfg: DiagnosticConfig,
) -> dict[str, Any]:
    """
    Appelle l'interface réelle de estimate_cauchy_divergence_slope.
    """

    try:
        result = estimate_cauchy_divergence_slope(
            res,
            q_over_m2=q_over_m2,
            tail_fraction=tail_fraction,
            min_points=cfg.min_slope_points,
            q_floor=cfg.q_floor,
        )

    except (ValueError, FloatingPointError) as exc:
        return {
            "slope_p": float("nan"),
            "slope_r2": float("nan"),
            "slope_n_points": 0,
            "slope_status": "not_available",
            "slope_error": str(exc),
            "slope_eps_min": float("nan"),
            "slope_eps_max": float("nan"),
        }

    if not isinstance(result, dict):
        raise TypeError(
            "estimate_cauchy_divergence_slope doit retourner un dictionnaire."
        )

    required = (
        "slope",
        "r2",
        "n_points",
        "eps_min",
        "eps_max",
    )

    missing = [
        key
        for key in required
        if key not in result
    ]

    if missing:
        raise KeyError(
            "Champs absents du résultat de l'ajustement : "
            + ", ".join(missing)
        )

    return {
        "slope_p": float(result["slope"]),
        "slope_r2": float(result["r2"]),
        "slope_n_points": int(result["n_points"]),
        "slope_status": "ok",
        "slope_error": "",
        "slope_eps_min": float(result["eps_min"]),
        "slope_eps_max": float(result["eps_max"]),
    }


# ============================================================================
# INTÉGRATION DU TEMPS PROPRE
# ============================================================================

def _compute_tau(
    res: ScatteringResult,
    omega_sq: np.ndarray,
) -> tuple[np.ndarray, float]:
    """
    Appelle l'interface réelle de compute_bohmian_proper_time.
    """

    result = compute_bohmian_proper_time(
        res,
        omega_sq=omega_sq,
    )

    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError(
            "compute_bohmian_proper_time doit retourner "
            "(tau_cumulative, tau_final)."
        )

    tau_cumulative = _as_float_array(
        result[0],
        "tau_cumulative",
    )

    tau_final = _finite_float(
        result[1],
        "tau_final",
    )

    if len(tau_cumulative) != len(res.r_star_grid):
        raise ValueError(
            "La longueur de tau_cumulative ne correspond pas "
            "à celle de r_star_grid."
        )

    if not np.all(np.isfinite(tau_cumulative)):
        raise FloatingPointError(
            "tau_cumulative contient des valeurs non finies."
        )

    return tau_cumulative, tau_final


# ============================================================================
# INTÉGRATION RADIALE
# ============================================================================

def _integrate_radial(
    cfg: DiagnosticConfig,
    a_over_M: float,
    r_star_max: float,
) -> ScatteringResult:
    """
    Construit KerrParameters puis appelle le solveur réel.

    Le nombre de points conserve la densité demandée :

        num_points = points_per_unit_r_star
                     * (r_star_max - r_star_min)

    Cette convention donne approximativement un pas constant
    en r_star.
    """

    a = a_over_M * cfg.M

    params = KerrParameters(
        M=cfg.M,
        a=a,
    )

    num_points = int(
        cfg.points_per_unit_r_star
        * (r_star_max - cfg.r_star_min)
    )

    if num_points < 20:
        raise ValueError(
            "Le nombre de points calculé est inférieur à 20."
        )

    result = integrate_carter_radial(
        params=params,
        omega=cfg.omega,
        l=cfg.l,
        m=cfg.m,
        mu=cfg.mu,
        r_star_min=cfg.r_star_min,
        r_star_max=r_star_max,
        num_points=num_points,
        rtol=cfg.rtol,
        atol=cfg.atol,
    )

    if not isinstance(result, ScatteringResult):
        raise TypeError(
            "integrate_carter_radial n'a pas retourné "
            "une instance de ScatteringResult."
        )

    return result


# ============================================================================
# ANALYSE D'UNE CONFIGURATION
# ============================================================================

def run_single_point(
    cfg: DiagnosticConfig,
    a_over_M: float,
    r_star_max: float,
    tail_fraction: float,
    include_angular_term: bool,
    radial_result: Optional[ScatteringResult] = None,
) -> dict[str, Any]:
    """
    Analyse une configuration complète.

    Si radial_result est fourni, le solveur radial n'est pas relancé.

    Cette possibilité permet à main() de réutiliser la même solution
    radiale pour plusieurs fractions de queue et options angulaires.
    """

    a_over_M = _finite_float(
        a_over_M,
        "a_over_M",
    )

    r_star_max = _finite_float(
        r_star_max,
        "r_star_max",
    )

    tail_fraction = _finite_float(
        tail_fraction,
        "tail_fraction",
    )

    if not (0.0 < a_over_M < 1.0):
        raise ValueError(
            "a_over_M doit satisfaire 0 < a_over_M < 1."
        )

    if not (0.0 < tail_fraction <= 1.0):
        raise ValueError(
            "tail_fraction doit appartenir à ]0, 1]."
        )

    if not isinstance(
        include_angular_term,
        (bool, np.bool_),
    ):
        raise TypeError(
            "include_angular_term doit être booléen."
        )

    # ------------------------------------------------------------
    # Ligne de résultat initialisée.
    # ------------------------------------------------------------

    row: dict[str, Any] = {
        "a_over_M": a_over_M,
        "M": cfg.M,
        "omega": cfg.omega,
        "l": cfg.l,
        "m": cfg.m,
        "mu": cfg.mu,
        "r_star_min": cfg.r_star_min,
        "r_star_max": r_star_max,
        "tail_fraction": tail_fraction,
        "include_angular_term": bool(include_angular_term),
        "num_points": int(
            cfg.points_per_unit_r_star
            * (r_star_max - cfg.r_star_min)
        ),
        "k_minus": float("nan"),
        "kappa_minus": float("nan"),
        "eps_minus_terminal": float("nan"),
        "eps_minus_terminal_representable": False,
        "slope_p": float("nan"),
        "slope_r2": float("nan"),
        "slope_n_points": 0,
        "slope_status": "not_evaluated",
        "slope_error": "",
        "slope_eps_min": float("nan"),
        "slope_eps_max": float("nan"),
        "tau_final": float("nan"),
        "tau_growth_regime": "not_evaluated",
        "tau_r2_linear": float("nan"),
        "tau_r2_exp_log_increment": float("nan"),
        "tau_linear_slope": float("nan"),
        "tau_exp_rate": float("nan"),
        "tau_growth_n_points": 0,
        "frac_omega2_gt_0": float("nan"),
        "frac_omega2_lt_0": float("nan"),
        "frac_q_finite": float("nan"),
        "q_min": float("nan"),
        "q_max": float("nan"),
        "omega2_min": float("nan"),
        "omega2_max": float("nan"),
        "omega2_zero_crossings": -1,
        "wronskian_drift": float("nan"),
        "inversion_residual_max": float("nan"),
        "finite_potential_fraction": float("nan"),
        "asymptotic_basis": "",
        "solver_nfev": -1,
        "status": "not_started",
        "error": "",
    }

    try:
        # --------------------------------------------------------
        # 1. Intégration radiale.
        # --------------------------------------------------------

        if radial_result is None:
            res = _integrate_radial(
                cfg,
                a_over_M,
                r_star_max,
            )
        else:
            res = radial_result

        if not isinstance(res, ScatteringResult):
            raise TypeError(
                "radial_result doit être une instance de ScatteringResult."
            )

        if res.eps_minus_grid is None:
            raise ValueError(
                "Le résultat radial ne contient pas eps_minus_grid."
            )

        # --------------------------------------------------------
        # 2. Extraction des diagnostics radiaux.
        # --------------------------------------------------------

        eps_minus = np.asarray(
            res.eps_minus_grid,
            dtype=np.float64,
        )

        if len(eps_minus) == 0:
            raise ValueError(
                "eps_minus_grid est vide."
            )

        row["k_minus"] = float(res.k_minus)
        row["wronskian_drift"] = float(
            res.wronskian_drift
        )
        row["inversion_residual_max"] = float(
            res.inversion_residual_max
        )
        row["finite_potential_fraction"] = float(
            res.finite_potential_fraction
        )
        row["asymptotic_basis"] = str(
            res.asymptotic_basis
        )
        row["solver_nfev"] = int(
            res.solver_nfev
        )

        row["eps_minus_terminal"] = float(
            eps_minus[-1]
        )

        row["eps_minus_terminal_representable"] = bool(
            eps_minus[-1] > 0.0
        )

        row["kappa_minus"] = float(
            res.params.kappa_minus
        )

        # --------------------------------------------------------
        # 3. Calcul du facteur conforme.
        # --------------------------------------------------------

        q_over_m2, omega_sq = _compute_profiles(
            res,
            cfg,
            include_angular_term,
        )

        finite_q = (
            np.isfinite(q_over_m2)
        )

        finite_omega = (
            np.isfinite(omega_sq)
        )

        if not np.any(finite_q):
            raise FloatingPointError(
                "Le profil Q/m² ne contient aucune valeur finie."
            )

        if not np.any(finite_omega):
            raise FloatingPointError(
                "Le profil Omega² ne contient aucune valeur finie."
            )

        row["frac_q_finite"] = float(
            np.mean(finite_q)
        )

        row["frac_omega2_gt_0"] = float(
            np.mean(
                omega_sq[finite_omega] > 0.0
            )
        )

        row["frac_omega2_lt_0"] = float(
            np.mean(
                omega_sq[finite_omega] < 0.0
            )
        )

        row["q_min"] = float(
            np.min(q_over_m2[finite_q])
        )

        row["q_max"] = float(
            np.max(q_over_m2[finite_q])
        )

        row["omega2_min"] = float(
            np.min(omega_sq[finite_omega])
        )

        row["omega2_max"] = float(
            np.max(omega_sq[finite_omega])
        )

        # --------------------------------------------------------
        # 4. Détection des changements de signe de Omega².
        # --------------------------------------------------------

        from integrate_modes import count_sign_changes

        row["omega2_zero_crossings"] = int(
            count_sign_changes(
                omega_sq,
                atol=1e-12,
            )
        )

        # --------------------------------------------------------
        # 5. Estimation de la pente log-log.
        # --------------------------------------------------------

        slope = _estimate_slope(
            res,
            q_over_m2,
            tail_fraction,
            cfg,
        )

        row.update(slope)

        # --------------------------------------------------------
        # 6. Intégration du temps propre effectif.
        # --------------------------------------------------------

        tau_cumulative, tau_final = _compute_tau(
            res,
            omega_sq,
        )

        row["tau_final"] = float(
            tau_final
        )

        # --------------------------------------------------------
        # 7. Analyse descriptive de la croissance de tau.
        # --------------------------------------------------------

        growth = _fit_tau_growth_law(
            np.asarray(
                res.r_star_grid,
                dtype=np.float64,
            ),
            tau_cumulative,
            tail_fraction,
        )

        row["tau_growth_regime"] = str(
            growth["regime"]
        )

        row["tau_r2_linear"] = float(
            growth["r2_linear"]
        )

        row["tau_r2_exp_log_increment"] = float(
            growth["r2_exp_log_increment"]
        )

        row["tau_linear_slope"] = float(
            growth["linear_slope"]
        )

        row["tau_exp_rate"] = float(
            growth["exp_rate"]
        )

        row["tau_growth_n_points"] = int(
            growth["n_points"]
        )

        # --------------------------------------------------------
        # 8. Statut final.
        # --------------------------------------------------------

        if row["slope_status"] == "ok":
            row["status"] = "ok"
        else:
            row["status"] = "ok_slope_unavailable"

    except Exception as exc:
        row["status"] = "error"
        row["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return row


# ============================================================================
# CACHE DES INTÉGRATIONS RADIALES
# ============================================================================

def _run_cached_configuration(
    cfg: DiagnosticConfig,
    a_over_M: float,
    r_star_max: float,
) -> tuple[Optional[ScatteringResult], Optional[str]]:
    """
    Effectue une seule intégration radiale.

    Le résultat sera réutilisé pour les différentes valeurs de
    tail_fraction et include_angular_term.
    """

    try:
        result = _integrate_radial(
            cfg,
            a_over_M,
            r_star_max,
        )

        return result, None

    except Exception as exc:
        message = (
            f"{type(exc).__name__}: {exc}"
        )

        return None, message


# ============================================================================
# RAPPORT CSV
# ============================================================================

def _write_csv(
    rows: list[dict[str, Any]],
    output_path: str,
) -> None:
    """Écrit toutes les configurations dans un CSV."""

    if not rows:
        raise ValueError(
            "Aucune ligne à exporter."
        )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================================
# AFFICHAGE
# ============================================================================

def _format_number(
    value: Any,
    fmt: str = ".4e",
) -> str:
    """Formate une valeur numérique sans planter sur NaN."""

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return "N/A"

    if not np.isfinite(number):
        return "N/A"

    return format(number, fmt)


def _print_report(
    rows: list[dict[str, Any]],
) -> None:
    """Affiche le tableau synthétique."""

    header = (
        f"{'a/M':>5} | "
        f"{'ang':>5} | "
        f"{'r*_max':>7} | "
        f"{'tail':>5} | "
        f"{'eps_min':>11} | "
        f"{'p':>9} | "
        f"{'R2_p':>7} | "
        f"{'tau_fin':>12} | "
        f"{'regime_tau':>27} | "
        f"{'W_drift':>10} | "
        f"{'status':>22}"
    )

    print()
    print(header)
    print("-" * len(header))

    for row in rows:
        print(
            f"{row['a_over_M']:5.2f} | "
            f"{str(row['include_angular_term']):>5} | "
            f"{row['r_star_max']:7.0f} | "
            f"{row['tail_fraction']:5.2f} | "
            f"{_format_number(row['eps_minus_terminal'], '.3e'):>11} | "
            f"{_format_number(row['slope_p'], '.5f'):>9} | "
            f"{_format_number(row['slope_r2'], '.5f'):>7} | "
            f"{_format_number(row['tau_final'], '.4e'):>12} | "
            f"{row['tau_growth_regime']:>27} | "
            f"{_format_number(row['wronskian_drift'], '.2e'):>10} | "
            f"{row['status']:>22}"
        )

    failures = [
        row
        for row in rows
        if row["status"] == "error"
    ]

    slope_unavailable = [
        row
        for row in rows
        if row["slope_status"] != "ok"
        and row["status"] != "error"
    ]

    print()
    print(f"Nombre de configurations : {len(rows)}")
    print(f"Échecs complets           : {len(failures)}")
    print(f"Pentes non évaluées       : {len(slope_unavailable)}")

    if failures:
        print()
        print("DÉTAIL DES ÉCHECS")
        print("-" * 78)

        for row in failures:
            print(
                f"a/M={row['a_over_M']:.3f}, "
                f"r*_max={row['r_star_max']:.1f}, "
                f"tail={row['tail_fraction']:.2f}, "
                f"angular={row['include_angular_term']}"
            )

            print(
                f"  {row['error']}"
            )


# ============================================================================
# ANALYSE DES VARIATIONS DE PENTE
# ============================================================================

def _print_slope_sensitivity(
    rows: list[dict[str, Any]],
) -> None:
    """
    Compare les pentes entre fenêtres r_star_max et fractions de queue.

    Les comparaisons sont effectuées à spin et option angulaire fixes.
    """

    print()
    print("=" * 88)
    print("ANALYSE DE SENSIBILITÉ DE LA PENTE")
    print("=" * 88)

    groups: dict[tuple[float, bool, float], list[dict[str, Any]]] = {}

    for row in rows:
        if row["slope_status"] != "ok":
            continue

        key = (
            float(row["a_over_M"]),
            bool(row["include_angular_term"]),
            float(row["tail_fraction"]),
        )

        groups.setdefault(
            key,
            [],
        ).append(row)

    for key, group in sorted(groups.items()):
        a_over_M, angular, tail_fraction = key

        group = sorted(
            group,
            key=lambda item: item["r_star_max"],
        )

        print()
        print(
            f"a/M={a_over_M:.3f} | "
            f"angular={angular} | "
            f"tail_fraction={tail_fraction:.2f}"
        )

        previous: Optional[dict[str, Any]] = None

        for row in group:
            p = float(row["slope_p"])

            if previous is None:
                variation = float("nan")
                variation_text = "initial"
            else:
                variation = p - float(previous["slope_p"])

                variation_text = (
                    f"Delta p={variation:+.6f}"
                )

            print(
                f"  r*_max={row['r_star_max']:7.1f} | "
                f"p={p:+.7f} | "
                f"R²={row['slope_r2']:.6f} | "
                f"{variation_text}"
            )

            previous = row


# ============================================================================
# ANALYSE DE L'EFFET ANGULAIRE
# ============================================================================

def _print_angular_sensitivity(
    rows: list[dict[str, Any]],
) -> None:
    """
    Compare les résultats avec et sans terme angulaire.

    La comparaison exige que les autres paramètres soient identiques.
    """

    print()
    print("=" * 88)
    print("ANALYSE DE SENSIBILITÉ AU TERME ANGULAIRE")
    print("=" * 88)

    lookup: dict[tuple[float, float, float], dict[bool, dict[str, Any]]] = {}

    for row in rows:
        key = (
            float(row["a_over_M"]),
            float(row["r_star_max"]),
            float(row["tail_fraction"]),
        )

        lookup.setdefault(
            key,
            {},
        )[bool(row["include_angular_term"])] = row

    for key, pair in sorted(lookup.items()):
        if False not in pair or True not in pair:
            continue

        radial = pair[False]
        angular = pair[True]

        delta_p = float("nan")
        delta_tau = float("nan")
        delta_positive = float("nan")

        if (
            np.isfinite(radial["slope_p"])
            and np.isfinite(angular["slope_p"])
        ):
            delta_p = (
                float(angular["slope_p"])
                - float(radial["slope_p"])
            )

        if (
            np.isfinite(radial["tau_final"])
            and np.isfinite(angular["tau_final"])
        ):
            delta_tau = (
                float(angular["tau_final"])
                - float(radial["tau_final"])
            )

        if (
            np.isfinite(radial["frac_omega2_gt_0"])
            and np.isfinite(angular["frac_omega2_gt_0"])
        ):
            delta_positive = (
                float(angular["frac_omega2_gt_0"])
                - float(radial["frac_omega2_gt_0"])
            )

        print(
            f"a/M={key[0]:.2f} | "
            f"r*_max={key[1]:6.1f} | "
            f"tail={key[2]:.2f} | "
            f"Delta p={_format_number(delta_p, '.5f')} | "
            f"Delta tau={_format_number(delta_tau, '.5e')} | "
            f"Delta frac(Omega²>0)={_format_number(delta_positive, '.5f')}"
        )


# ============================================================================
# MAIN
# ============================================================================

def main() -> int:
    """
    Lance le balayage complet.

    Retour :
        0 : toutes les configurations ont été calculées.
        1 : au moins une configuration a échoué.
        2 : erreur de configuration ou erreur globale.
    """

    cfg = DiagnosticConfig()

    try:
        _validate_config(cfg)

    except Exception as exc:
        print(
            f"Erreur de configuration : {type(exc).__name__}: {exc}"
        )
        return 2

    rows: list[dict[str, Any]] = []

    total_radial = (
        len(cfg.a_over_M_list)
        * len(cfg.r_star_max_list)
    )

    total_profiles = (
        total_radial
        * len(cfg.include_angular_options)
        * len(cfg.tail_fractions)
    )

    print("=" * 88)
    print("AUDIT DE SENSIBILITÉ : PENTE CAUCHY ET TEMPS PROPRE EFFECTIF")
    print("=" * 88)

    print(f"M                       : {cfg.M}")
    print(f"omega                   : {cfg.omega}")
    print(f"l                       : {cfg.l}")
    print(f"m                       : {cfg.m}")
    print(f"mu                      : {cfg.mu}")
    print(f"r_star_min              : {cfg.r_star_min}")
    print(f"r_star_max              : {cfg.r_star_max_list}")
    print(f"tail_fractions          : {cfg.tail_fractions}")
    print(f"include_angular_options : {cfg.include_angular_options}")
    print(f"theta                   : {cfg.theta}")
    print(f"hbar_over_m             : {cfg.hbar_over_m}")
    print(f"points/unit r_star      : {cfg.points_per_unit_r_star}")
    print()
    print(f"Intégrations radiales prévues : {total_radial}")
    print(f"Configurations analysées     : {total_profiles}")
    print()

    radial_counter = 0

    # ------------------------------------------------------------------
    # Boucle sur les spins.
    # ------------------------------------------------------------------

    for a_over_M in cfg.a_over_M_list:

        # --------------------------------------------------------------
        # Boucle sur les extensions radiales.
        # --------------------------------------------------------------

        for r_star_max in cfg.r_star_max_list:

            radial_counter += 1

            print(
                f"[RADIAL {radial_counter}/{total_radial}] "
                f"a/M={a_over_M:.3f}, "
                f"r*_max={r_star_max:.1f}"
            )

            # ----------------------------------------------------------
            # Une seule intégration radiale par couple (a/M, r*_max).
            # ----------------------------------------------------------

            radial_result, radial_error = _run_cached_configuration(
                cfg,
                a_over_M,
                r_star_max,
            )

            # ----------------------------------------------------------
            # Si l'intégration échoue, conserver toutes les configurations
            # prévues avec un statut d'échec explicite.
            # ----------------------------------------------------------

            if radial_result is None:

                for include_ang in cfg.include_angular_options:
                    for tail_frac in cfg.tail_fractions:

                        row = {
                            "a_over_M": float(a_over_M),
                            "M": cfg.M,
                            "omega": cfg.omega,
                            "l": cfg.l,
                            "m": cfg.m,
                            "mu": cfg.mu,
                            "r_star_min": cfg.r_star_min,
                            "r_star_max": float(r_star_max),
                            "tail_fraction": float(tail_frac),
                            "include_angular_term": bool(include_ang),
                            "num_points": int(
                                cfg.points_per_unit_r_star
                                * (r_star_max - cfg.r_star_min)
                            ),
                            "k_minus": float("nan"),
                            "kappa_minus": float("nan"),
                            "eps_minus_terminal": float("nan"),
                            "eps_minus_terminal_representable": False,
                            "slope_p": float("nan"),
                            "slope_r2": float("nan"),
                            "slope_n_points": 0,
                            "slope_status": "not_available",
                            "slope_error": "",
                            "slope_eps_min": float("nan"),
                            "slope_eps_max": float("nan"),
                            "tau_final": float("nan"),
                            "tau_growth_regime": "not_available",
                            "tau_r2_linear": float("nan"),
                            "tau_r2_exp_log_increment": float("nan"),
                            "tau_linear_slope": float("nan"),
                            "tau_exp_rate": float("nan"),
                            "tau_growth_n_points": 0,
                            "frac_omega2_gt_0": float("nan"),
                            "frac_omega2_lt_0": float("nan"),
                            "frac_q_finite": float("nan"),
                            "q_min": float("nan"),
                            "q_max": float("nan"),
                            "omega2_min": float("nan"),
                            "omega2_max": float("nan"),
                            "omega2_zero_crossings": -1,
                            "wronskian_drift": float("nan"),
                            "inversion_residual_max": float("nan"),
                            "finite_potential_fraction": float("nan"),
                            "asymptotic_basis": "",
                            "solver_nfev": -1,
                            "status": "error",
                            "error": radial_error or "Échec radial inconnu.",
                        }

                        rows.append(row)

                print(
                    f"  Échec radial : {radial_error}"
                )

                continue

            # ----------------------------------------------------------
            # Réutilisation de la solution radiale.
            # ----------------------------------------------------------

            for include_ang in cfg.include_angular_options:

                for tail_frac in cfg.tail_fractions:

                    row = run_single_point(
                        cfg=cfg,
                        a_over_M=a_over_M,
                        r_star_max=r_star_max,
                        tail_fraction=tail_frac,
                        include_angular_term=include_ang,
                        radial_result=radial_result,
                    )

                    rows.append(row)

                    print(
                        f"  angular={str(include_ang):5} | "
                        f"tail={tail_frac:.2f} | "
                        f"p={_format_number(row['slope_p'], '.5f')} | "
                        f"R²={_format_number(row['slope_r2'], '.5f')} | "
                        f"tau={_format_number(row['tau_final'], '.5e')} | "
                        f"status={row['status']}"
                    )

    # ------------------------------------------------------------------
    # Export CSV.
    # ------------------------------------------------------------------

    try:
        _write_csv(
            rows,
            cfg.output_csv,
        )

    except Exception as exc:
        print()
        print(
            f"Erreur d'écriture CSV : {type(exc).__name__}: {exc}"
        )
        return 2

    # ------------------------------------------------------------------
    # Rapports synthétiques.
    # ------------------------------------------------------------------

    _print_report(rows)

    _print_slope_sensitivity(rows)

    _print_angular_sensitivity(rows)

    # ------------------------------------------------------------------
    # Conclusion logicielle.
    # ------------------------------------------------------------------

    failures = [
        row
        for row in rows
        if row["status"] == "error"
    ]

    print()
    print("=" * 88)
    print("FIN DE L'AUDIT")
    print("=" * 88)

    print(
        f"Fichier CSV : {cfg.output_csv}"
    )

    print(
        f"Configurations traitées : {len(rows)}"
    )

    print(
        f"Échecs complets : {len(failures)}"
    )

    print()
    print(
        "Interprétation : les résultats permettent d'examiner la "
        "sensibilité numérique aux fenêtres, aux fractions de queue "
        "et au terme angulaire. Ils ne constituent pas une validation "
        "physique de l'asymptotique."
    )

    if failures:
        return 1

    return 0


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

if __name__ == "__main__":
    raise SystemExit(main())
