# convergence.py

from typing import Any, Dict, List, Optional
import math


def _is_finite_number(value: Any) -> bool:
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
    Étude de convergence à trois résolutions.

    `values` doit être ordonné de la résolution la plus grossière
    vers la résolution la plus fine :

        [Q_N, Q_2N, Q_4N]

    Le rapport de raffinement est :

        r = h_coarse / h_medium = h_medium / h_fine

    Pour une résolution N, 2N, 4N, on a r = 2.
    """

    if len(values) < 3:
        raise ValueError(
            "La convergence nécessite au moins trois résolutions."
        )

    if refinement_ratio <= 1.0:
        raise ValueError("refinement_ratio doit être strictement > 1.")

    q_coarse = values[-3]
    q_medium = values[-2]
    q_fine = values[-1]

    if not (
        _is_finite_number(q_coarse)
        and _is_finite_number(q_medium)
        and _is_finite_number(q_fine)
    ):
        return {
            "values": [q_coarse, q_medium, q_fine],
            "refinement_ratio": refinement_ratio,
            "abs_diff_coarse_medium": None,
            "abs_diff_medium_fine": None,
            "observed_order": None,
            "richardson_extrapolated_value": None,
            "fine_grid_error_estimate": None,
            "fine_grid_relative_error_estimate": None,
            "convergence_status": "not_assessable_non_finite_value",
        }

    q_coarse = float(q_coarse)
    q_medium = float(q_medium)
    q_fine = float(q_fine)

    diff_coarse_medium = q_medium - q_coarse
    diff_medium_fine = q_fine - q_medium

    abs_diff_coarse_medium = abs(diff_coarse_medium)
    abs_diff_medium_fine = abs(diff_medium_fine)

    observed_order: Optional[float] = None
    richardson_value: Optional[float] = None
    fine_error: Optional[float] = None
    relative_error: Optional[float] = None

    if abs_diff_medium_fine <= 1e-15:
        if abs_diff_coarse_medium <= 1e-15:
            richardson_value = q_fine
            fine_error = 0.0
            relative_error = 0.0

        return {
            "values": [q_coarse, q_medium, q_fine],
            "refinement_ratio": refinement_ratio,
            "abs_diff_coarse_medium": abs_diff_coarse_medium,
            "abs_diff_medium_fine": abs_diff_medium_fine,
            "observed_order": observed_order,
            "richardson_extrapolated_value": richardson_value,
            "fine_grid_error_estimate": fine_error,
            "fine_grid_relative_error_estimate": relative_error,
            "convergence_status": (
                "saturated_or_not_assessable"
                if richardson_value is None
                else "converged_within_requested_tolerance"
            ),
        }

    observed_order = math.log(
        abs_diff_coarse_medium / abs_diff_medium_fine
    ) / math.log(refinement_ratio)

    denominator = refinement_ratio**observed_order - 1.0

    if abs(denominator) > 1e-15:
        richardson_value = q_fine + (
            diff_medium_fine / denominator
        )

        fine_error = abs(
            diff_medium_fine / denominator
        )

        if abs(richardson_value) > 1e-15:
            relative_error = fine_error / abs(richardson_value)

    status = _classify_convergence(
        observed_order,
        relative_error,
        tolerance,
    )

    return {
        "values": [q_coarse, q_medium, q_fine],
        "refinement_ratio": refinement_ratio,
        "abs_diff_coarse_medium": abs_diff_coarse_medium,
        "abs_diff_medium_fine": abs_diff_medium_fine,
        "observed_order": observed_order,
        "richardson_extrapolated_value": richardson_value,
        "fine_grid_error_estimate": fine_error,
        "fine_grid_relative_error_estimate": relative_error,
        "convergence_status": status,
    }


def _classify_convergence(
    observed_order: Optional[float],
    relative_error: Optional[float],
    tolerance: float,
) -> str:
    if observed_order is None:
        return "not_assessable"

    if observed_order <= 0.0:
        return "not_convergent_or_non_asymptotic"

    if relative_error is None:
        return "order_estimated_error_not_defined"

    if relative_error < tolerance:
        return "converged_within_requested_tolerance"

    return "converging_but_tolerance_not_reached"
