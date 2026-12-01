#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
extend_ring_singularity.py

Exploration numérique du domaine intérieur de Kerr,
depuis l'intérieur de l'horizon de Cauchy jusqu'à un
cutoff radial strictement positif.

=======================================================================
CONTRAT SCIENTIFIQUE
=======================================================================

Ce fichier NE TRAVERSE PAS r = 0.

Il étudie un domaine :

    r_end < r < r_start < r_-

pour Kerr sous-extrémal chi > 0.

Pour chi = 0, il n'existe pas de r_- distinct.
Le cas Schwarzschild est donc traité séparément :

    r_end < r_start < r_+ = 2M.

Le terme « approche de la singularité annulaire » est réservé
au cas :

    chi > 0
    theta = pi/2
    r_end > 0.

Pour theta != pi/2, il s'agit d'une approche radiale vers
la région r -> 0 à angle polaire fixé, mais pas d'une approche
de l'anneau singulier Sigma = 0.

=======================================================================
CONTRACT DU SOLVEUR
=======================================================================

run_interior_quantum_extension() est un point de raccordement
vers le solveur physique réel.

Le mode --dummy sert uniquement à tester :

    - la construction du domaine ;
    - les contrats de sortie ;
    - les exports ;
    - la convergence ;
    - la stabilité des indicateurs.

Il ne valide aucune propriété physique du modèle.

=======================================================================
SORTIES
=======================================================================

results_ring_singularity/
    ring_singularity_extension.csv
    ring_singularity_report.json
    execution_manifest.json
"""


from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import traceback

import numpy as np


# ======================================================================
# CONVERGENCE
# ======================================================================

try:
    from convergence import convergence_study

except ImportError:

    def convergence_study(
        values: List[float],
        refinement_ratio: float = 2.0,
        tolerance: float = 1e-3,
    ) -> Dict[str, Any]:

        if len(values) < 3:
            raise ValueError(
                "Au moins trois valeurs sont requises."
            )

        if (
            not math.isfinite(
                refinement_ratio
            )
            or refinement_ratio <= 1.0
        ):
            raise ValueError(
                "refinement_ratio doit être > 1."
            )

        f1, f2, f3 = [
            float(v)
            for v in values[-3:]
        ]

        if not all(
            math.isfinite(v)
            for v in (f1, f2, f3)
        ):
            return {
                "values": list(values),
                "observed_order": None,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status":
                    "invalid_non_finite_input",
            }

        d21 = f2 - f1
        d32 = f3 - f2

        eps = np.finfo(float).eps

        if (
            abs(d21) <= eps
            and abs(d32) <= eps
        ):
            return {
                "values": list(values),
                "observed_order": None,
                "richardson_extrapolated_value": f3,
                "fine_grid_error_estimate": 0.0,
                "fine_grid_relative_error_estimate": 0.0,
                "convergence_status":
                    "saturated_or_stable",
            }

        if abs(d32) <= eps:
            return {
                "values": list(values),
                "observed_order": None,
                "richardson_extrapolated_value": f3,
                "fine_grid_error_estimate": 0.0,
                "fine_grid_relative_error_estimate": 0.0,
                "convergence_status":
                    "fine_difference_below_machine_threshold",
            }

        if d21 * d32 <= 0.0:
            return {
                "values": list(values),
                "observed_order": None,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status":
                    "oscillatory_non_monotonic",
            }

        ratio = abs(d21 / d32)

        if (
            ratio <= 0.0
            or not math.isfinite(ratio)
        ):
            return {
                "values": list(values),
                "observed_order": None,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status":
                    "invalid_difference_ratio",
            }

        p = (
            math.log(ratio)
            /
            math.log(refinement_ratio)
        )

        denominator = (
            refinement_ratio**p
            - 1.0
        )

        if abs(denominator) <= eps:
            richardson = f3
        else:
            richardson = (
                f3
                + (f3 - f2)
                / denominator
            )

        if not math.isfinite(
            richardson
        ):
            return {
                "values": list(values),
                "observed_order": p,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status":
                    "non_finite_richardson",
            }

        error = abs(
            richardson - f3
        )

        scale = max(
            abs(richardson),
            np.finfo(float).tiny,
        )

        relative_error = (
            error / scale
        )

        status = (
            "converged_within_requested_tolerance"
            if relative_error <= tolerance
            else
            "converging_but_tolerance_not_reached"
        )

        return {
            "values": list(values),
            "observed_order": p,
            "richardson_extrapolated_value":
                richardson,
            "fine_grid_error_estimate":
                error,
            "fine_grid_relative_error_estimate":
                relative_error,
            "convergence_status":
                status,
        }


# ======================================================================
# STATUTS
# ======================================================================

SCRIPT_NAME = (
    "extend_ring_singularity.py"
)

SCRIPT_VERSION = (
    "2.0-audit"
)

STATUS_COMPLETED = "completed"
STATUS_NOT_RUN = "not_run"
STATUS_NOT_APPLICABLE = "not_applicable"


# ======================================================================
# CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class InteriorDomainConfig:

    mass: float = 1.0

    theta_values: Tuple[float, ...] = (
        math.pi / 2.0,
        math.pi / 3.0,
    )

    omega: float = 0.5

    m_azimuthal: int = 1

    l_multipole: int = 1

    field_mass: float = 0.0

    chi_values: Tuple[float, ...] = (
        0.0,
        0.1,
        0.3,
        0.5,
        0.7,
        0.9,
        0.99,
    )

    r_singularity_cutoff: float = 1e-5

    inner_horizon_offset: float = 1e-4

    base_resolution: int = 4000

    convergence_factor: int = 2

    convergence_tolerance: float = 1e-3

    output_dir: str = (
        "results_ring_singularity"
    )


# ======================================================================
# UTILITAIRES
# ======================================================================

def utc_now() -> str:

    return (
        datetime.now(
            timezone.utc
        ).isoformat()
    )


def _is_finite_number(
    value: Any,
) -> bool:

    if isinstance(
        value,
        (bool, np.bool_),
    ):
        return False

    try:
        return math.isfinite(
            float(value)
        )
    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return False


def _json_safe(
    value: Any,
) -> Any:

    if isinstance(
        value,
        dict,
    ):
        return {
            str(k):
                _json_safe(v)
            for k, v
            in value.items()
        }

    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            _json_safe(v)
            for v in value
        ]

    if isinstance(
        value,
        np.ndarray,
    ):
        return _json_safe(
            value.tolist()
        )

    if isinstance(
        value,
        np.generic,
    ):
        return _json_safe(
            value.item()
        )

    if isinstance(
        value,
        float,
    ):
        return (
            value
            if math.isfinite(value)
            else None
        )

    if isinstance(
        value,
        int,
    ):
        return int(value)

    if isinstance(
        value,
        bool,
    ):
        return value

    if isinstance(
        value,
        str,
    ):
        return value

    if value is None:
        return None

    return str(value)


def _sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        for block in iter(
            lambda:
                f.read(
                    1024 * 1024
                ),
            b"",
        ):
            digest.update(
                block
            )

    return digest.hexdigest()


def _write_json(
    path: Path,
    payload: Dict[str, Any],
) -> None:

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            _json_safe(
                payload
            ),
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


# ======================================================================
# VALIDATION CONFIGURATION
# ======================================================================

def validate_config(
    cfg: InteriorDomainConfig,
) -> None:

    if (
        not math.isfinite(
            cfg.mass
        )
        or cfg.mass <= 0.0
    ):
        raise ValueError(
            "mass doit être strictement positive."
        )

    if not math.isfinite(
        cfg.omega
    ):
        raise ValueError(
            "omega doit être finie."
        )

    if (
        not math.isfinite(
            cfg.field_mass
        )
        or cfg.field_mass < 0.0
    ):
        raise ValueError(
            "field_mass doit être >= 0."
        )

    if cfg.m_azimuthal < 0:
        raise ValueError(
            "m_azimuthal doit être >= 0."
        )

    if cfg.l_multipole < 0:
        raise ValueError(
            "l_multipole doit être >= 0."
        )

    if (
        not math.isfinite(
            cfg.r_singularity_cutoff
        )
        or cfg.r_singularity_cutoff <= 0.0
    ):
        raise ValueError(
            "r_singularity_cutoff doit être > 0."
        )

    if (
        not math.isfinite(
            cfg.inner_horizon_offset
        )
        or cfg.inner_horizon_offset <= 0.0
    ):
        raise ValueError(
            "inner_horizon_offset doit être > 0."
        )

    if cfg.base_resolution < 2:
        raise ValueError(
            "base_resolution doit être >= 2."
        )

    if cfg.convergence_factor < 2:
        raise ValueError(
            "convergence_factor doit être >= 2."
        )

    if (
        not math.isfinite(
            cfg.convergence_tolerance
        )
        or cfg.convergence_tolerance <= 0.0
    ):
        raise ValueError(
            "convergence_tolerance doit être > 0."
        )

    if not cfg.chi_values:
        raise ValueError(
            "chi_values ne peut pas être vide."
        )

    if not cfg.theta_values:
        raise ValueError(
            "theta_values ne peut pas être vide."
        )

    for chi in cfg.chi_values:

        if (
            not math.isfinite(chi)
            or not (
                0.0 <= chi < 1.0
            )
        ):
            raise ValueError(
                f"chi invalide : {chi}"
            )

    for theta in cfg.theta_values:

        if (
            not math.isfinite(
                theta
            )
            or not (
                0.0 <= theta <= math.pi
            )
        ):
            raise ValueError(
                f"theta invalide : {theta}"
            )

    if len(
        set(cfg.chi_values)
    ) != len(
        cfg.chi_values
    ):
        raise ValueError(
            "chi_values contient des doublons."
        )

    if len(
        set(cfg.theta_values)
    ) != len(
        cfg.theta_values
    ):
        raise ValueError(
            "theta_values contient des doublons."
        )


# ======================================================================
# CONTRAT DU SOLVEUR
# ======================================================================

def _validate_solver_result(
    result: Dict[str, Any],
    label: str,
) -> None:

    if not isinstance(
        result,
        dict,
    ):
        raise TypeError(
            f"{label} doit retourner un dictionnaire."
        )

    required = (
        "omega_conf_min",
        "omega_conf_max",
        "q_conf_asymptotic",
        "tau_eff_interior",
        "ds_eff_dsigma_exponent",
        "is_cauchy_regular",
    )

    missing = [
        key
        for key in required
        if key not in result
    ]

    if missing:
        raise ValueError(
            f"{label} : observables manquantes : "
            f"{', '.join(missing)}"
        )

    continuous = (
        "omega_conf_min",
        "omega_conf_max",
        "q_conf_asymptotic",
        "tau_eff_interior",
        "ds_eff_dsigma_exponent",
    )

    for key in continuous:

        if not _is_finite_number(
            result[key]
        ):
            raise ValueError(
                f"{label} : {key} "
                "doit être fini."
            )

    if not isinstance(
        result[
            "is_cauchy_regular"
        ],
        (bool, np.bool_),
    ):
        raise TypeError(
            f"{label} : "
            "is_cauchy_regular "
            "doit être booléen."
        )


# ======================================================================
# INVARIANTS DE KERR
# ======================================================================

def compute_kerr_interior_invariants(
    M: float,
    chi: float,
    r: float,
    theta: float,
) -> Dict[str, float]:

    if (
        not math.isfinite(M)
        or M <= 0.0
    ):
        raise ValueError(
            "M doit être > 0."
        )

    if (
        not math.isfinite(chi)
        or not (
            0.0 <= chi < 1.0
        )
    ):
        raise ValueError(
            "chi doit appartenir à [0,1[."
        )

    if (
        not math.isfinite(r)
        or r < 0.0
    ):
        raise ValueError(
            "r doit être >= 0."
        )

    if (
        not math.isfinite(theta)
        or not (
            0.0 <= theta <= math.pi
        )
    ):
        raise ValueError(
            "theta doit appartenir à [0,pi]."
        )

    a = chi * M

    cos_theta = math.cos(
        theta
    )

    sin_theta = math.sin(
        theta
    )

    sigma = (
        r**2
        + a**2
        * cos_theta**2
    )

    delta = (
        r**2
        - 2.0 * M * r
        + a**2
    )

    if sigma == 0.0:

        kretschmann = float(
            "inf"
        )

    else:

        ac = (
            a * cos_theta
        )

        numerator = (
            r**6
            - 15.0
            * r**4
            * ac**2
            + 15.0
            * r**2
            * ac**4
            - ac**6
        )

        kretschmann = (
            48.0
            * M**2
            * numerator
            / sigma**6
        )

    return {

        "r":
            float(r),

        "theta":
            float(theta),

        "sigma":
            float(sigma),

        "delta":
            float(delta),

        "sin_theta":
            float(sin_theta),

        "cos_theta":
            float(cos_theta),

        "kretschmann":
            float(kretschmann),

        "is_sigma_zero":
            bool(
                sigma == 0.0
            ),

        "equatorial":
            bool(
                math.isclose(
                    theta,
                    math.pi / 2.0,
                    abs_tol=1e-12,
                )
            ),
    }


# ======================================================================
# SOLVEUR RÉEL
# ======================================================================

def run_interior_quantum_extension(
    cfg: InteriorDomainConfig,
    chi: float,
    theta: float,
    r_start: float,
    r_end: float,
    resolution: int,
) -> Dict[str, Any]:

    raise NotImplementedError(
        "Raccordement requis vers le solveur intérieur "
        "Kerr-Madelung-Bohm réel. "
        "Aucun résultat physique ne doit être fabriqué ici."
    )


# ======================================================================
# SOLVEUR SYNTHÉTIQUE
# ======================================================================

def make_dummy_interior_solver() -> Callable[..., Dict[str, Any]]:

    def dummy_solver(
        cfg: InteriorDomainConfig,
        chi: float,
        theta: float,
        r_start: float,
        r_end: float,
        resolution: int,
    ) -> Dict[str, Any]:

        h = 1.0 / float(
            resolution
        )

        return {

            "omega_conf_min":
                0.125
                + 0.05 * h,

            "omega_conf_max":
                1.450
                + 0.10 * h,

            "q_conf_asymptotic":
                -1.020
                - 0.20 * h,

            "tau_eff_interior":
                2.500
                + 0.35 * h,

            "ds_eff_dsigma_exponent":
                -0.985
                + 0.02 * h,

            "is_cauchy_regular":
                True,
        }

    return dummy_solver


# ======================================================================
# DOMAINE RADIAL
# ======================================================================

def _compute_radial_domain(
    cfg: InteriorDomainConfig,
    chi: float,
) -> Dict[str, Any]:

    r_end = (
        cfg.r_singularity_cutoff
    )

    M = cfg.mass

    if math.isclose(
        chi,
        0.0,
        abs_tol=1e-12,
    ):

        r_plus = (
            2.0 * M
        )

        if r_end >= r_plus:
            return {
                "r_plus":
                    r_plus,
                "r_minus":
                    None,
                "r_start":
                    None,
                "r_end":
                    r_end,
                "domain_status":
                    "invalid_cutoff_outside_domain",
            }

        available = (
            r_plus
            - r_end
        )

        offset = min(
            cfg.inner_horizon_offset,
            0.5 * available,
        )

        r_start = (
            r_plus
            - offset
        )

        if not (
            r_end
            < r_start
            < r_plus
        ):
            return {
                "r_plus":
                    r_plus,
                "r_minus":
                    None,
                "r_start":
                    r_start,
                "r_end":
                    r_end,
                "domain_status":
                    "invalid_schwarzschild_radial_interval",
            }

        return {
            "r_plus":
                r_plus,
            "r_minus":
                None,
            "r_start":
                r_start,
            "r_end":
                r_end,
            "domain_status":
                "schwarzschild_inside_event_horizon",
        }

    a = (
        chi * M
    )

    discriminant = (
        M**2
        - a**2
    )

    if discriminant <= 0.0:
        return {
            "r_plus":
                None,
            "r_minus":
                None,
            "r_start":
                None,
            "r_end":
                r_end,
            "domain_status":
                "invalid_extremal_or_superextremal_limit",
        }

    sqrt_term = math.sqrt(
        discriminant
    )

    r_plus = (
        M + sqrt_term
    )

    r_minus = (
        M - sqrt_term
    )

    available_interval = (
        r_minus
        - r_end
    )

    if available_interval <= 0.0:
        return {
            "r_plus":
                r_plus,
            "r_minus":
                r_minus,
            "r_start":
                None,
            "r_end":
                r_end,
            "domain_status":
                "invalid_inner_horizon_interval",
        }

    effective_offset = min(
        cfg.inner_horizon_offset,
        0.1
        * available_interval,
    )

    r_start = (
        r_minus
        - effective_offset
    )

    if not (
        r_end
        < r_start
        < r_minus
    ):
        return {
            "r_plus":
                r_plus,
            "r_minus":
                r_minus,
            "r_start":
                r_start,
            "r_end":
                r_end,
            "domain_status":
                "invalid_inner_horizon_interval",
        }

    return {
        "r_plus":
            r_plus,

        "r_minus":
            r_minus,

        "r_start":
            r_start,

        "r_end":
            r_end,

        "domain_status":
            "inside_inner_horizon",
    }


# ======================================================================
# CLASSIFICATION PHYSIQUE DU RÉGIME
# ======================================================================

def _classify_regime(
    chi: float,
    theta: float,
) -> str:

    equatorial = math.isclose(
        theta,
        math.pi / 2.0,
        abs_tol=1e-9,
    )

    if math.isclose(
        chi,
        0.0,
        abs_tol=1e-12,
    ):
        return (
            "schwarzschild_central_singularity_approach"
        )

    if equatorial:
        return (
            "kerr_ring_singularity_approach"
        )

    return (
        "kerr_off_equatorial_r_to_zero_approach"
    )


# ======================================================================
# ÉVALUATION
# ======================================================================

def evaluate_interior_point(
    cfg: InteriorDomainConfig,
    chi: float,
    theta: float,
    solver_fn: Callable[..., Dict[str, Any]],
) -> Dict[str, Any]:

    domain = (
        _compute_radial_domain(
            cfg,
            chi,
        )
    )

    r_start = (
        domain["r_start"]
    )

    r_end = (
        domain["r_end"]
    )

    regime = (
        _classify_regime(
            chi,
            theta,
        )
    )

    if (
        domain["domain_status"]
        not in (
            "inside_inner_horizon",
            "schwarzschild_inside_event_horizon",
        )
    ):

        return {

            "chi":
                chi,

            "a":
                chi * cfg.mass,

            "r_plus":
                domain[
                    "r_plus"
                ],

            "r_minus":
                domain[
                    "r_minus"
                ],

            "theta":
                theta,

            "regime":
                regime,

            "r_start":
                r_start,

            "r_end":
                r_end,

            "domain_status":
                domain[
                    "domain_status"
                ],

            "solver_status":
                STATUS_NOT_RUN,

            "convergence_status":
                "not_run",

            "resolutions_used":
                [],

            "ring_singularity_reached":
                False,

            "ring_singularity_reached_reason":
                "r_end_is_strictly_positive",
        }

    if r_start is None:
        raise RuntimeError(
            "Domaine déclaré valide mais r_start est None."
        )

    inv = (
        compute_kerr_interior_invariants(
            cfg.mass,
            chi,
            r_end,
            theta,
        )
    )

    resolutions = (
        cfg.base_resolution,
        cfg.base_resolution
        * cfg.convergence_factor,
        cfg.base_resolution
        * cfg.convergence_factor**2,
    )

    results = []

    for resolution in resolutions:

        result = solver_fn(
            cfg,
            chi,
            theta,
            r_start,
            r_end,
            resolution,
        )

        _validate_solver_result(
            result,
            (
                f"solveur intérieur "
                f"chi={chi}, "
                f"theta={theta}, "
                f"resolution={resolution}"
            ),
        )

        results.append(
            dict(result)
        )

    continuous_observables = (
        "omega_conf_min",
        "omega_conf_max",
        "q_conf_asymptotic",
        "tau_eff_interior",
        "ds_eff_dsigma_exponent",
    )

    convergence_report = {}

    for key in continuous_observables:

        study = convergence_study(
            [
                float(
                    result[key]
                )
                for result
                in results
            ],
            refinement_ratio=
                float(
                    cfg.convergence_factor
                ),
            tolerance=
                cfg.convergence_tolerance,
        )

        for metric, value in (
            study.items()
        ):

            if metric == "values":
                continue

            convergence_report[
                f"convergence_{key}_{metric}"
            ] = value

    cauchy_values = [
        bool(
            result[
                "is_cauchy_regular"
            ]
        )
        for result in results
    ]

    cauchy_stable = (
        cauchy_values[0]
        ==
        cauchy_values[1]
        ==
        cauchy_values[2]
    )

    tau_status = (
        convergence_report[
            "convergence_tau_eff_interior_convergence_status"
        ]
    )

    tau_relative_error = (
        convergence_report[
            "convergence_tau_eff_interior_fine_grid_relative_error_estimate"
        ]
    )

    ring_condition = (
        chi > 0.0
        and math.isclose(
            theta,
            math.pi / 2.0,
            abs_tol=1e-9,
        )
    )

    return {

        "chi":
            float(chi),

        "a":
            float(
                chi * cfg.mass
            ),

        "a_over_M":
            float(chi),

        "r_plus":
            float(
                domain["r_plus"]
            ),

        "r_minus":
            (
                float(
                    domain["r_minus"]
                )
                if domain["r_minus"]
                is not None
                else None
            ),

        "theta":
            float(theta),

        "regime":
            regime,

        "r_start":
            float(r_start),

        "r_end":
            float(r_end),

        "domain_status":
            domain[
                "domain_status"
            ],

        "sigma_at_cutoff":
            inv["sigma"],

        "delta_at_cutoff":
            inv["delta"],

        "kretschmann_at_cutoff":
            inv["kretschmann"],

        "ring_condition_at_cutoff":
            ring_condition,

        "ring_singularity_reached":
            False,

        "ring_singularity_reached_reason":
            (
                "Le calcul s'arrête à r_end > 0 ; "
                "Sigma=0 n'est donc pas atteint."
            ),

        **results[-1],

        "resolutions_used":
            list(resolutions),

        "resolution_count":
            len(resolutions),

        **convergence_report,

        "is_cauchy_regular_values":
            cauchy_values,

        "is_cauchy_regular_stable":
            cauchy_stable,

        "convergence_rel_err_tau":
            tau_relative_error,

        "convergence_status":
            tau_status,

        "solver_status":
            STATUS_COMPLETED,
    }


# ======================================================================
# AUDIT DES RÉSULTATS
# ======================================================================

def audit_records(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:

    non_finite = []

    invalid_domains = []

    for index, record in enumerate(
        records
    ):

        for key, value in (
            record.items()
        ):

            if isinstance(
                value,
                (float, np.floating),
            ):

                if not math.isfinite(
                    float(value)
                ):
                    non_finite.append(
                        {
                            "record_index":
                                index,
                            "field":
                                key,
                            "value":
                                str(value),
                        }
                    )

        if record.get(
            "domain_status"
        ) not in (
            "inside_inner_horizon",
            "schwarzschild_inside_event_horizon",
        ):

            if (
                record.get(
                    "solver_status"
                )
                != STATUS_NOT_RUN
            ):
                invalid_domains.append(
                    {
                        "record_index":
                            index,
                        "domain_status":
                            record.get(
                                "domain_status"
                            ),
                    }
                )

    return {

        "record_count":
            len(records),

        "non_finite_numeric_fields":
            non_finite,

        "invalid_domain_records":
            invalid_domains,

        "audit_status":
            (
                "passed"
                if (
                    not non_finite
                    and not invalid_domains
                )
                else
                "failed"
            ),
    }


# ======================================================================
# EXPORT CSV
# ======================================================================

def export_csv(
    path: Path,
    records: List[Dict[str, Any]],
) -> None:

    safe_records = [
        _json_safe(
            record
        )
        for record
        in records
    ]

    if not safe_records:
        raise ValueError(
            "Aucun résultat à exporter."
        )

    fieldnames = list(
        dict.fromkeys(
            key
            for record
            in safe_records
            for key
            in record.keys()
        )
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="raise",
        )

        writer.writeheader()

        for record in safe_records:

            writer.writerow(
                {
                    key:
                        (
                            ""
                            if value is None
                            else value
                        )
                    for key, value
                    in record.items()
                }
            )


# ======================================================================
# EXPORT RAPPORT
# ======================================================================

def export_interior_report(
    cfg: InteriorDomainConfig,
    records: List[Dict[str, Any]],
) -> None:

    output_dir = Path(
        cfg.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        output_dir
        /
        "ring_singularity_extension.csv"
    )

    json_path = (
        output_dir
        /
        "ring_singularity_report.json"
    )

    manifest_path = (
        output_dir
        /
        "execution_manifest.json"
    )

    export_csv(
        csv_path,
        records,
    )

    audit = audit_records(
        records
    )

    report = {

        "metadata": {

            "timestamp_utc":
                utc_now(),

            "script":
                SCRIPT_NAME,

            "script_version":
                SCRIPT_VERSION,

            "python_version":
                platform.python_version(),

            "numpy_version":
                np.__version__,

            "platform":
                platform.platform(),

            "record_count":
                len(records),
        },

        "config":
            _json_safe(
                asdict(cfg)
            ),

        "geometric_contract": {

            "kerr_sigma":
                "Sigma = r^2 + a^2 cos(theta)^2",

            "ring_condition":
                (
                    "La singularité annulaire "
                    "correspond à Sigma=0, "
                    "donc r=0 et theta=pi/2."
                ),

            "cutoff_policy":
                (
                    "r_end est strictement positif ; "
                    "la singularité elle-même n'est jamais "
                    "évaluée directement."
                ),

            "kerr_domain":
                (
                    "Pour chi>0 : "
                    "r_end < r_start < r_-."
                ),

            "schwarzschild_domain":
                (
                    "Pour chi=0 : "
                    "r_end < r_start < r_+=2M."
                ),
        },

        "coordinate_contract": {

            "required":
                (
                    "Le solveur physique raccordé doit "
                    "employer des coordonnées régulières "
                    "aux horizons."
                ),

            "examples":
                [
                    "Kerr-Schild",
                    "formes ingoing adaptées",
                ],
        },

        "convergence_contract": {

            "resolutions":
                [
                    "N",
                    "N*factor",
                    "N*factor^2",
                ],

            "continuous_observables":
                [
                    "omega_conf_min",
                    "omega_conf_max",
                    "q_conf_asymptotic",
                    "tau_eff_interior",
                    "ds_eff_dsigma_exponent",
                ],

            "boolean_observable":
                (
                    "is_cauchy_regular "
                    "est évalué par stabilité."
                ),
        },

        "methodological_notes": {

            "dummy_mode":
                (
                    "Le solveur synthétique ne constitue "
                    "pas une validation physique."
                ),

            "off_equatorial":
                (
                    "theta != pi/2 ne doit pas être "
                    "qualifié de trajectoire vers "
                    "l'anneau singulier."
                ),

            "cauchy_regular":
                (
                    "La stabilité de l'indicateur "
                    "ne constitue pas à elle seule "
                    "une démonstration de régularité "
                    "géométrique."
                ),
        },

        "audit":
            audit,

        "results":
            _json_safe(
                records
            ),
    }

    _write_json(
        json_path,
        report,
    )

    manifest = {

        "timestamp_utc":
            utc_now(),

        "script":
            SCRIPT_NAME,

        "script_version":
            SCRIPT_VERSION,

        "files":
            {
                "csv":
                    {
                        "path":
                            str(csv_path),

                        "sha256":
                            _sha256_file(
                                csv_path
                            ),
                    },

                "json":
                    {
                        "path":
                            str(json_path),

                        "sha256":
                            _sha256_file(
                                json_path
                            ),
                    },
            },

        "audit_status":
            audit[
                "audit_status"
            ],
    }

    _write_json(
        manifest_path,
        manifest,
    )


# ======================================================================
# MAIN
# ======================================================================

def main(
    cfg: Optional[
        InteriorDomainConfig
    ] = None,

    solver_fn: Optional[
        Callable[..., Dict[str, Any]]
    ] = None,

    allow_dummy_fallback:
        bool = False,
) -> List[Dict[str, Any]]:

    cfg = (
        cfg
        if cfg is not None
        else InteriorDomainConfig()
    )

    validate_config(
        cfg
    )

    if solver_fn is None:

        if allow_dummy_fallback:

            solver_fn = (
                make_dummy_interior_solver()
            )

        else:

            solver_fn = (
                run_interior_quantum_extension
            )

    records = []

    for chi in (
        cfg.chi_values
    ):

        for theta in (
            cfg.theta_values
        ):

            try:

                record = (
                    evaluate_interior_point(
                        cfg,
                        chi,
                        theta,
                        solver_fn,
                    )
                )

                records.append(
                    record
                )

            except Exception as exc:

                raise RuntimeError(
                    (
                        "Échec du calcul intérieur "
                        f"chi={chi}, theta={theta}: "
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    )
                ) from exc

    export_interior_report(
        cfg,
        records,
    )

    return records


# ======================================================================
# CLI
# ======================================================================

def _build_parser():

    parser = argparse.ArgumentParser(
        description=(
            "Exploration numérique du domaine "
            "intérieur de Kerr."
        )
    )

    parser.add_argument(
        "--dummy",
        action="store_true",
        help=(
            "Utiliser le solveur synthétique. "
            "Ce mode valide uniquement la "
            "chaîne logicielle."
        ),
    )

    return parser


if __name__ == "__main__":

    parser = (
        _build_parser()
    )

    args = (
        parser.parse_args()
    )

    try:

        records = main(
            allow_dummy_fallback=
                args.dummy
        )

        print(
            "Calcul intérieur terminé."
        )

        print(
            f"Enregistrements : "
            f"{len(records)}"
        )

    except NotImplementedError as exc:

        print(
            f"Erreur d'intégration : {exc}",
            file=sys.stderr,
        )

        sys.exit(1)

    except Exception as exc:

        print(
            f"Échec : "
            f"{type(exc).__name__}: "
            f"{exc}",
            file=sys.stderr,
        )

        traceback.print_exc()

        sys.exit(2)
