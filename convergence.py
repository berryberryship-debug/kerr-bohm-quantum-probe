#!/usr/bin/env python3
"""
convergence.py

Outils communs d'étude de convergence à trois résolutions et extrapolation
de Richardson.

Les valeurs doivent être ordonnées de la résolution la plus grossière à la
plus fine. L'estimation d'ordre suppose un régime asymptotique et une
convergence monotone des trois valeurs.
"""

from typing import Any, Dict, List
import math


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def convergence_study(
    values: List[Any],
    refinement_ratio: float = 2.0,
    tolerance: float = 1e-3,
) -> Dict[str, Any]:
    """
    Étude de convergence sur les trois dernières résolutions.

    Pour N, r*N, r²*N :
      p_obs = ln(|Q_N-Q_rN| / |Q_rN-Q_r²N|) / ln(r)

    Richardson :
      Q_ext = Q_fine + (Q_fine-Q_medium)/(r**p_obs - 1)

    L'erreur fine estimée est |Q_ext-Q_fine|.

    Une valeur relative n'est pas définie lorsque Q_ext est nul ou
    numériquement très proche de zéro.
    """
    if len(values) < 3:
        raise ValueError("Trois résolutions au minimum sont requises.")

    if (
        not _finite_number(refinement_ratio)
        or float(refinement_ratio) <= 1.0
    ):
        raise ValueError("refinement_ratio doit être fini et strictement > 1.")

    if not _finite_number(tolerance) or float(tolerance) <= 0.0:
        raise ValueError("tolerance doit être finie et strictement positive.")

    ratio = float(refinement_ratio)
    tol = float(tolerance)
    selected = values[-3:]

    result: Dict[str, Any] = {
        "values": selected,
        "refinement_ratio": ratio,
        "abs_diff_coarse_medium": None,
        "abs_diff_medium_fine": None,
        "observed_order": None,
        "richardson_extrapolated_value": None,
        "fine_grid_error_estimate": None,
        "fine_grid_relative_error_estimate": None,
        "convergence_status": "not_assessable",
    }

    if not all(_finite_number(value) for value in selected):
        result["convergence_status"] = "not_assessable_non_finite_value"
        return result

    q_coarse, q_medium, q_fine = map(float, selected)
    d_coarse_medium = q_medium - q_coarse
    d_medium_fine = q_fine - q_medium

    abs_d_coarse_medium = abs(d_coarse_medium)
    abs_d_medium_fine = abs(d_medium_fine)

    result["values"] = [q_coarse, q_medium, q_fine]
    result["abs_diff_coarse_medium"] = abs_d_coarse_medium
    result["abs_diff_medium_fine"] = abs_d_medium_fine

    eps = 1e-15

    if abs_d_coarse_medium <= eps and abs_d_medium_fine <= eps:
        result.update({
            "richardson_extrapolated_value": q_fine,
            "fine_grid_error_estimate": 0.0,
            "fine_grid_relative_error_estimate": 0.0,
            "convergence_status": "saturated_or_stable",
        })
        return result

    if abs_d_coarse_medium <= eps or abs_d_medium_fine <= eps:
        result["convergence_status"] = "saturated_or_not_assessable"
        return result

    # Richardson standard exige ici un comportement monotone vers la limite.
    if d_coarse_medium * d_medium_fine < 0.0:
        result["convergence_status"] = "oscillatory_non_monotonic"
        return result

    order = math.log(
        abs_d_coarse_medium / abs_d_medium_fine
    ) / math.log(ratio)
    result["observed_order"] = order

    if not math.isfinite(order) or order <= 0.0:
        result["convergence_status"] = "not_convergent_or_non_asymptotic"
        return result

    try:
        denominator = ratio ** order - 1.0
    except OverflowError:
        result["convergence_status"] = "richardson_not_assessable"
        return result

    if not math.isfinite(denominator) or abs(denominator) <= eps:
        result["convergence_status"] = "richardson_not_assessable"
        return result

    extrapolated = q_fine + d_medium_fine / denominator
    fine_error = abs(d_medium_fine / denominator)

    relative_error = (
        fine_error / abs(extrapolated)
        if abs(extrapolated) > eps
        else None
    )

    result.update({
        "richardson_extrapolated_value": extrapolated,
        "fine_grid_error_estimate": fine_error,
        "fine_grid_relative_error_estimate": relative_error,
    })

    if relative_error is None:
        status = "relative_error_not_defined"
    elif relative_error < tol:
        status = "converged_within_requested_tolerance"
    else:
        status = "converging_but_tolerance_not_reached"

    result["convergence_status"] = status
    return result
