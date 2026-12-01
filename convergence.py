
# convergence.py

from typing import Any, Dict, List, Optional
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
    Étude à trois résolutions ou davantage.

    Les trois dernières valeurs doivent correspondre à :
        N, r*N, r²*N

    Ordre des valeurs : grossière -> moyenne -> fine.
    """

    if len(values) < 3:
        raise ValueError("Trois résolutions au minimum sont requises.")

    if not math.isfinite(refinement_ratio) or refinement_ratio <= 1:
        raise ValueError("Le rapport de raffinement doit être fini et > 1.")

    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("La tolérance doit être finie et positive.")

    selected = values[-3:]

    if not all(_finite_number(v) for v in selected):
        return {
            "values": selected,
            "refinement_ratio": refinement_ratio,
            "observed_order": None,
            "richardson_extrapolated_value": None,
            "fine_grid_error_estimate": None,
            "fine_grid_relative_error_estimate": None,
            "convergence_status": "not_assessable_non_finite_value",
        }

    q0, q1, q2 = map(float, selected)

    d01 = q1 - q0
    d12 = q2 - q1

    abs_d01 = abs(d01)
    abs_d12 = abs(d12)

    result = {
        "values": [q0, q1, q2],
        "refinement_ratio": refinement_ratio,
        "abs_diff_coarse_medium": abs_d01,
        "abs_diff_medium_fine": abs_d12,
        "observed_order": None,
        "richardson_extrapolated_value": None,
        "fine_grid_error_estimate": None,
        "fine_grid_relative_error_estimate": None,
        "convergence_status": "not_assessable",
    }

    eps = 1e-15

    # Les deux différences sont nulles : valeur numériquement stable.
    if abs_d01 <= eps and abs_d12 <= eps:
        result.update({
            "richardson_extrapolated_value": q2,
            "fine_grid_error_estimate": 0.0,
            "fine_grid_relative_error_estimate": 0.0,
            "convergence_status": "saturated_or_stable",
        })
        return result

    # Une seule différence nulle : ordre non estimable.
    if abs_d01 <= eps or abs_d12 <= eps:
        result["convergence_status"] = "saturated_or_not_assessable"
        return result

    # Une alternance du sens de variation signale une suite oscillante.
    if d01 * d12 < 0:
        result["convergence_status"] = "oscillatory_non_monotonic"
        return result

    order = math.log(abs_d01 / abs_d12) / math.log(refinement_ratio)

    result["observed_order"] = order

    if not math.isfinite(order) or order <= 0:
        result["convergence_status"] = "not_convergent_or_non_asymptotic"
        return result

    denominator = refinement_ratio ** order - 1.0

    if not math.isfinite(denominator) or abs(denominator) <= eps:
        result["convergence_status"] = "richardson_not_assessable"
        return result

    extrapolated = q2 + d12 / denominator
    fine_error = abs(d12 / denominator)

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
    elif relative_error < tolerance:
        status = "converged_within_requested_tolerance"
    else:
        status = "converging_but_tolerance_not_reached"

    result["convergence_status"] = status
    return result
