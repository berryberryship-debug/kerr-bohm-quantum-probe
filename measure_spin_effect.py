#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
measure_spin_effect.py

Balayage comparatif de l'effet de rotation de Kerr,
chi = a/M, sur les observables du modèle quantique
Kerr-Madelung-Bohm.

OBJECTIF
--------
Mesurer l'évolution des observables en fonction de chi tout en
séparant explicitement :

    1. les grandeurs géométriques communes à Kerr et Schwarzschild ;
    2. les grandeurs spécifiques à Kerr ;
    3. les observables issues du solveur quantique ;
    4. les observables non applicables à chi = 0 ;
    5. les diagnostics de convergence numérique.

CONTRAT PHYSIQUE
----------------
Schwarzschild est utilisé uniquement comme référence pour les
grandeurs ayant une définition commune.

Schwarzschild ne possède pas de second horizon r_- distinct.
Il est donc interdit de construire artificiellement un delta
Schwarzschild pour les observables dépendant de r_-.

Le solveur quantique réel n'est PAS implémenté dans ce fichier.
La fonction :

    run_existing_quantum_pipeline()

constitue volontairement un point de raccordement.

Le mode --dummy sert uniquement à tester la chaîne logicielle,
les exports, la convergence et les contrats de données.

IMPORTANT
---------
Une réussite du mode --dummy ne constitue aucune validation
physique du modèle Kerr-Madelung-Bohm.

CONVERGENCE
-----------
Trois résolutions sont utilisées :

    N
    N * convergence_factor
    N * convergence_factor^2

La convergence de chaque observable continue est évaluée
indépendamment.

Les observables discrètes, telles que q_sign_changes, sont
traitées par stabilité et non par Richardson.

SORTIES
-------
results_spin_sweep/
    spin_effect_comparison.csv
    spin_effect_report.json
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
                "Au moins trois valeurs sont requises pour l'étude de convergence."
            )

        if not math.isfinite(refinement_ratio) or refinement_ratio <= 1.0:
            raise ValueError(
                "refinement_ratio doit être fini et strictement supérieur à 1."
            )

        clean = [float(v) for v in values]

        if not all(math.isfinite(v) for v in clean):
            return {
                "values": clean,
                "observed_order": None,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status": "invalid_non_finite_input",
            }

        f1, f2, f3 = clean[-3:]

        diff21 = f2 - f1
        diff32 = f3 - f2

        eps = np.finfo(float).eps

        if abs(diff21) <= eps and abs(diff32) <= eps:
            return {
                "values": clean,
                "observed_order": None,
                "richardson_extrapolated_value": f3,
                "fine_grid_error_estimate": 0.0,
                "fine_grid_relative_error_estimate": 0.0,
                "convergence_status": "saturated_or_stable",
            }

        if abs(diff32) <= eps:
            return {
                "values": clean,
                "observed_order": None,
                "richardson_extrapolated_value": f3,
                "fine_grid_error_estimate": 0.0,
                "fine_grid_relative_error_estimate": 0.0,
                "convergence_status": "fine_difference_below_machine_threshold",
            }

        if diff21 * diff32 <= 0.0:
            return {
                "values": clean,
                "observed_order": None,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status": "oscillatory_non_monotonic",
            }

        ratio = abs(diff21 / diff32)

        if ratio <= 0.0 or not math.isfinite(ratio):
            return {
                "values": clean,
                "observed_order": None,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status": "invalid_difference_ratio",
            }

        p = math.log(ratio) / math.log(refinement_ratio)

        if not math.isfinite(p):
            return {
                "values": clean,
                "observed_order": None,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status": "invalid_observed_order",
            }

        denominator = refinement_ratio**p - 1.0

        if abs(denominator) <= eps:
            richardson = f3
        else:
            richardson = f3 + (f3 - f2) / denominator

        if not math.isfinite(richardson):
            return {
                "values": clean,
                "observed_order": p,
                "richardson_extrapolated_value": None,
                "fine_grid_error_estimate": None,
                "fine_grid_relative_error_estimate": None,
                "convergence_status": "non_finite_richardson",
            }

        error = abs(richardson - f3)

        scale = max(abs(richardson), np.finfo(float).tiny)
        relative_error = error / scale

        if relative_error <= tolerance:
            status = "converged_within_requested_tolerance"
        else:
            status = "converging_but_tolerance_not_reached"

        return {
            "values": clean,
            "observed_order": p,
            "richardson_extrapolated_value": richardson,
            "fine_grid_error_estimate": error,
            "fine_grid_relative_error_estimate": relative_error,
            "convergence_status": status,
        }


# ======================================================================
# CONSTANTES ET STATUTS
# ======================================================================

SCRIPT_NAME = "measure_spin_effect.py"
SCRIPT_VERSION = "2.0-audit"

STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_NOT_RUN = "not_run"
STATUS_NOT_APPLICABLE = "not_applicable"


# ======================================================================
# CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class SweepConfig:

    mass: float = 1.0

    theta: float = math.pi / 2.0

    omega: float = 0.5

    m_azimuthal: int = 1

    l_multipole: int = 1

    field_mass: float = 0.0

    chi_values: Tuple[float, ...] = (
        0.0,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
        0.99,
    )

    base_resolution: int = 2000

    convergence_factor: int = 2

    convergence_tolerance: float = 1e-3

    r_inner_margin: float = 1e-4

    r_outer_max: float = 50.0

    output_dir: str = "results_spin_sweep"


# ======================================================================
# UTILITAIRES
# ======================================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_finite_number(value: Any) -> bool:

    if isinstance(value, (bool, np.bool_)):
        return False

    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _json_safe(value: Any) -> Any:

    if isinstance(value, dict):
        return {
            str(k): _json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, int):
        return int(value)

    if isinstance(value, str):
        return value

    if isinstance(value, bool):
        return value

    if value is None:
        return None

    return str(value)


def _sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def _write_json(path: Path, payload: Dict[str, Any]) -> None:

    safe = _json_safe(payload)

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            safe,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


# ======================================================================
# VALIDATION CONFIGURATION
# ======================================================================

def validate_config(cfg: SweepConfig) -> None:

    if not math.isfinite(cfg.mass) or cfg.mass <= 0.0:
        raise ValueError(
            "mass doit être strictement positive et finie."
        )

    if (
        not math.isfinite(cfg.theta)
        or not (0.0 <= cfg.theta <= math.pi)
    ):
        raise ValueError(
            "theta doit appartenir à [0, pi]."
        )

    if not math.isfinite(cfg.omega):
        raise ValueError(
            "omega doit être finie."
        )

    if (
        not math.isfinite(cfg.field_mass)
        or cfg.field_mass < 0.0
    ):
        raise ValueError(
            "field_mass doit être positive ou nulle."
        )

    if cfg.m_azimuthal < 0:
        raise ValueError(
            "m_azimuthal doit être positif ou nul."
        )

    if cfg.l_multipole < 0:
        raise ValueError(
            "l_multipole doit être positif ou nul."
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
        not math.isfinite(cfg.convergence_tolerance)
        or cfg.convergence_tolerance <= 0.0
    ):
        raise ValueError(
            "convergence_tolerance doit être strictement positive."
        )

    if (
        not math.isfinite(cfg.r_inner_margin)
        or cfg.r_inner_margin <= 0.0
    ):
        raise ValueError(
            "r_inner_margin doit être strictement positif."
        )

    if (
        not math.isfinite(cfg.r_outer_max)
        or cfg.r_outer_max <= 0.0
    ):
        raise ValueError(
            "r_outer_max doit être strictement positif."
        )

    if cfg.r_outer_max <= 2.0 * cfg.mass:
        raise ValueError(
            "r_outer_max doit être strictement supérieur "
            "à l'horizon Schwarzschild 2M."
        )

    if not cfg.chi_values:
        raise ValueError(
            "chi_values ne peut pas être vide."
        )

    for chi in cfg.chi_values:

        if (
            not math.isfinite(chi)
            or not (0.0 <= chi < 1.0)
        ):
            raise ValueError(
                f"Valeur chi invalide : {chi}. "
                "Domaine sous-extrémal [0,1[."
            )

    if len(set(cfg.chi_values)) != len(cfg.chi_values):
        raise ValueError(
            "chi_values contient des doublons."
        )


# ======================================================================
# CONTRAT DU SOLVEUR
# ======================================================================

def _validate_solver_result(
    result: Dict[str, Any],
    label: str,
    require_inner_horizon: bool,
) -> None:

    if not isinstance(result, dict):
        raise TypeError(
            f"{label} doit retourner un dictionnaire."
        )

    required = (
        "q_conf_min",
        "q_conf_max",
        "q_sign_changes",
        "reflection_transmission_ratio",
    )

    if require_inner_horizon:
        required = required + (
            "tau_eff_to_inner_margin",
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
        "q_conf_min",
        "q_conf_max",
        "reflection_transmission_ratio",
    )

    if require_inner_horizon:
        continuous = continuous + (
            "tau_eff_to_inner_margin",
        )

    for key in continuous:

        value = result[key]

        if not _is_finite_number(value):
            raise ValueError(
                f"{label} : {key} doit être un nombre fini."
            )

    sign_changes = result["q_sign_changes"]

    if (
        isinstance(sign_changes, (bool, np.bool_))
        or not isinstance(
            sign_changes,
            (int, np.integer),
        )
        or int(sign_changes) < 0
    ):
        raise TypeError(
            f"{label} : q_sign_changes doit être "
            "un entier positif ou nul."
        )


# ======================================================================
# GÉOMÉTRIE DE KERR
# ======================================================================

def compute_kerr_kinematics(
    M: float,
    chi: float,
    omega: float,
    m: int,
) -> Dict[str, Any]:

    if not math.isfinite(M) or M <= 0.0:
        raise ValueError(
            "M doit être strictement positive et finie."
        )

    if (
        not math.isfinite(chi)
        or not (0.0 <= chi < 1.0)
    ):
        raise ValueError(
            f"chi={chi} hors domaine [0,1[."
        )

    if not math.isfinite(omega):
        raise ValueError(
            "omega doit être finie."
        )

    if m < 0:
        raise ValueError(
            "m doit être positif ou nul."
        )

    a = chi * M

    discriminant = M * M - a * a

    if discriminant < 0.0:
        raise ArithmeticError(
            "Discriminant Kerr négatif."
        )

    sqrt_term = math.sqrt(discriminant)

    r_plus = M + sqrt_term

    r_minus = (
        M - sqrt_term
        if chi > 0.0
        else None
    )

    omega_plus = (
        a / (2.0 * M * r_plus)
    )

    kappa_plus = (
        sqrt_term /
        (2.0 * M * r_plus)
    )

    if r_minus is not None:

        if r_minus <= 0.0:
            raise ArithmeticError(
                "r_- doit être strictement positif "
                "pour Kerr sous-extrémal chi>0."
            )

        omega_minus = (
            a /
            (2.0 * M * r_minus)
        )

        kappa_minus_abs = (
            sqrt_term /
            (2.0 * M * r_minus)
        )

        kappa_minus_signed = (
            -kappa_minus_abs
        )

        omega_rel_minus = (
            omega -
            m * omega_minus
        )

    else:

        omega_minus = None
        kappa_minus_abs = None
        kappa_minus_signed = None
        omega_rel_minus = None

    omega_rel_plus = (
        omega -
        m * omega_plus
    )

    return {
        "chi": float(chi),
        "a": float(a),
        "a_over_M": float(chi),
        "r_plus": float(r_plus),
        "r_minus": (
            float(r_minus)
            if r_minus is not None
            else None
        ),
        "omega_plus": float(omega_plus),
        "omega_minus": (
            float(omega_minus)
            if omega_minus is not None
            else None
        ),
        "kappa_plus": float(kappa_plus),
        "kappa_minus": (
            float(kappa_minus_signed)
            if kappa_minus_signed is not None
            else None
        ),
        "kappa_minus_abs": (
            float(kappa_minus_abs)
            if kappa_minus_abs is not None
            else None
        ),
        "omega_rel_plus": float(
            omega_rel_plus
        ),
        "omega_rel_minus": (
            float(omega_rel_minus)
            if omega_rel_minus is not None
            else None
        ),
        "is_schwarzschild": (
            math.isclose(
                chi,
                0.0,
                abs_tol=1e-12,
            )
        ),
        "is_subextremal": True,
    }


# ======================================================================
# SOLVEUR RÉEL
# ======================================================================

def run_existing_quantum_pipeline(
    cfg: SweepConfig,
    chi: float,
    kerr_geom: Dict[str, Any],
    resolution: int,
) -> Dict[str, Any]:

    raise NotImplementedError(
        "Raccordement requis vers le pipeline quantique "
        "Kerr-Madelung-Bohm réel. Aucun résultat physique "
        "ne doit être fabriqué ici."
    )


# ======================================================================
# SOLVEUR SYNTHÉTIQUE
# ======================================================================

def make_dummy_spin_solver() -> Callable[..., Dict[str, Any]]:

    def dummy_solver(
        cfg: SweepConfig,
        chi: float,
        kerr_geom: Dict[str, Any],
        resolution: int,
    ) -> Dict[str, Any]:

        h = 1.0 / float(resolution)

        has_inner = chi > 0.0

        return {
            "q_conf_min":
                -0.850
                + 0.10 * h
                + 0.05 * chi,

            "q_conf_max":
                2.100
                + 0.20 * h
                + 0.10 * chi,

            "q_sign_changes":
                2 if chi > 0.2 else 0,

            "reflection_transmission_ratio":
                0.450
                + 0.05 * h
                - 0.02 * chi,

            "tau_eff_to_inner_margin":
                (
                    1.800
                    + 0.15 * h
                    + 0.20 * chi
                )
                if has_inner
                else None,
        }

    return dummy_solver


# ======================================================================
# CONVERGENCE D'UNE OBSERVABLE
# ======================================================================

def _study_observable(
    results: List[Dict[str, Any]],
    key: str,
    factor: int,
    tolerance: float,
) -> Dict[str, Any]:

    values = [
        float(result[key])
        for result in results
    ]

    study = convergence_study(
        values,
        refinement_ratio=float(factor),
        tolerance=tolerance,
    )

    report = {}

    for metric, value in study.items():

        if metric == "values":
            continue

        report[
            f"convergence_{key}_{metric}"
        ] = value

    return report


# ======================================================================
# ÉVALUATION D'UN SPIN
# ======================================================================

def evaluate_single_spin(
    cfg: SweepConfig,
    chi: float,
    solver_fn: Callable[..., Dict[str, Any]],
) -> Dict[str, Any]:

    geom = compute_kerr_kinematics(
        cfg.mass,
        chi,
        cfg.omega,
        cfg.m_azimuthal,
    )

    has_inner_horizon = chi > 0.0

    resolutions = (
        cfg.base_resolution,
        cfg.base_resolution
        * cfg.convergence_factor,
        cfg.base_resolution
        * cfg.convergence_factor**2,
    )

    if len(set(resolutions)) != 3:
        raise ValueError(
            f"Résolutions non distinctes : {resolutions}"
        )

    results: List[Dict[str, Any]] = []

    for resolution in resolutions:

        result = solver_fn(
            cfg,
            chi,
            geom,
            resolution,
        )

        _validate_solver_result(
            result,
            (
                f"solveur spin chi={chi} "
                f"résolution={resolution}"
            ),
            require_inner_horizon=has_inner_horizon,
        )

        results.append(dict(result))

    convergence_report: Dict[str, Any] = {}

    continuous_observables = [
        "q_conf_min",
        "q_conf_max",
        "reflection_transmission_ratio",
    ]

    if has_inner_horizon:
        continuous_observables.append(
            "tau_eff_to_inner_margin"
        )

    for key in continuous_observables:

        convergence_report.update(
            _study_observable(
                results,
                key,
                cfg.convergence_factor,
                cfg.convergence_tolerance,
            )
        )

    q_sign_values = [
        int(result["q_sign_changes"])
        for result in results
    ]

    q_sign_stable = (
        q_sign_values[0]
        == q_sign_values[1]
        == q_sign_values[2]
    )

    if has_inner_horizon:

        tau_status = convergence_report[
            "convergence_tau_eff_to_inner_margin_convergence_status"
        ]

        tau_relative_error = convergence_report[
            "convergence_tau_eff_to_inner_margin_fine_grid_relative_error_estimate"
        ]

    else:

        tau_status = (
            "not_applicable_schwarzschild_has_no_r_minus"
        )

        tau_relative_error = None

    final_result = dict(
        results[-1]
    )

    if not has_inner_horizon:
        final_result[
            "tau_eff_to_inner_margin"
        ] = None

    return {
        **geom,

        **final_result,

        "resolutions_used":
            list(resolutions),

        "resolution_count":
            len(resolutions),

        **convergence_report,

        "q_sign_changes_values":
            q_sign_values,

        "q_sign_changes_stable":
            q_sign_stable,

        "convergence_rel_err_tau":
            tau_relative_error,

        "convergence_tau_status":
            tau_status,

        "solver_status":
            STATUS_COMPLETED,

        "r_inner_margin":
            cfg.r_inner_margin,

        "r_outer_max":
            cfg.r_outer_max,
    }


# ======================================================================
# COMPARAISON SCHWARZSCHILD
# ======================================================================

def attach_schwarzschild_deltas(
    records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    baseline = next(
        (
            record
            for record in records
            if math.isclose(
                float(record["chi"]),
                0.0,
                abs_tol=1e-12,
            )
        ),
        None,
    )

    if baseline is None:
        raise ValueError(
            "La référence Schwarzschild chi=0 "
            "doit être incluse."
        )

    comparable_keys = (
        "r_plus",
        "kappa_plus",
        "omega_plus",
    )

    non_comparable_keys = (
        "r_minus",
        "omega_minus",
        "kappa_minus",
        "kappa_minus_abs",
        "omega_rel_minus",
        "q_conf_min",
        "q_conf_max",
        "q_sign_changes",
        "tau_eff_to_inner_margin",
        "reflection_transmission_ratio",
    )

    enriched = []

    for record in records:

        row = dict(record)

        for key in comparable_keys:

            value = record.get(key)
            base_value = baseline.get(key)

            if (
                _is_finite_number(value)
                and _is_finite_number(base_value)
            ):

                delta = (
                    float(value)
                    - float(base_value)
                )

                denominator = abs(
                    float(base_value)
                )

                if denominator > 1e-15:
                    relative = (
                        delta / denominator
                    )
                else:
                    relative = (
                        0.0
                        if abs(delta) <= 1e-15
                        else None
                    )

            else:

                delta = None
                relative = None

            row[
                f"delta_{key}"
            ] = delta

            row[
                f"rel_delta_{key}"
            ] = relative

        for key in non_comparable_keys:

            row[
                f"delta_{key}"
            ] = None

            row[
                f"rel_delta_{key}"
            ] = None

        if math.isclose(
            float(record["chi"]),
            0.0,
            abs_tol=1e-12,
        ):

            row[
                "schwarzschild_comparison_status"
            ] = "reference"

        else:

            row[
                "schwarzschild_comparison_status"
            ] = (
                "partial_common_geometry_only"
            )

        enriched.append(row)

    return enriched


# ======================================================================
# AUDIT DES RÉSULTATS
# ======================================================================

def audit_records(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:

    diagnostics = []

    finite_failures = []

    for index, record in enumerate(records):

        for key, value in record.items():

            if isinstance(
                value,
                (float, np.floating),
            ):

                if not math.isfinite(
                    float(value)
                ):
                    finite_failures.append(
                        {
                            "record_index": index,
                            "field": key,
                            "value": str(value),
                        }
                    )

        if (
            record.get("solver_status")
            != STATUS_COMPLETED
        ):
            diagnostics.append(
                {
                    "record_index": index,
                    "status":
                        record.get(
                            "solver_status"
                        ),
                }
            )

    return {
        "record_count":
            len(records),

        "non_finite_numeric_fields":
            finite_failures,

        "solver_diagnostics":
            diagnostics,

        "audit_status":
            (
                "passed"
                if not finite_failures
                else "failed_non_finite_values"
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
        _json_safe(record)
        for record in records
    ]

    if not safe_records:
        raise ValueError(
            "Impossible d'exporter un tableau vide."
        )

    fieldnames = list(
        dict.fromkeys(
            key
            for record in safe_records
            for key in record.keys()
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
# EXPORT GLOBAL
# ======================================================================

def export_results(
    cfg: SweepConfig,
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
        output_dir /
        "spin_effect_comparison.csv"
    )

    json_path = (
        output_dir /
        "spin_effect_report.json"
    )

    manifest_path = (
        output_dir /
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

        "comparison_contract": {

            "reference":
                "Schwarzschild chi=0",

            "common_geometry_observables":
                [
                    "r_plus",
                    "kappa_plus",
                    "omega_plus",
                ],

            "not_directly_comparable_to_schwarzschild":
                [
                    "r_minus",
                    "omega_minus",
                    "kappa_minus",
                    "kappa_minus_abs",
                    "omega_rel_minus",
                    "q_conf_min",
                    "q_conf_max",
                    "q_sign_changes",
                    "tau_eff_to_inner_margin",
                    "reflection_transmission_ratio",
                ],

            "reason":
                (
                    "Schwarzschild ne possède pas "
                    "d'horizon interne Kerr r_- distinct. "
                    "Les observables qui dépendent "
                    "explicitement de r_- ne sont donc "
                    "pas transformées artificiellement "
                    "en différences par rapport à chi=0."
                ),
        },

        "methodological_contract": {

            "real_solver":
                (
                    "run_existing_quantum_pipeline "
                    "doit être raccordé au solveur physique réel."
                ),

            "dummy_solver":
                (
                    "Le mode --dummy valide uniquement "
                    "la chaîne logicielle et les exports."
                ),

            "convergence":
                [
                    "N",
                    "N*factor",
                    "N*factor^2",
                ],

            "discrete_observable_policy":
                (
                    "q_sign_changes est traité par "
                    "stabilité inter-résolutions."
                ),
        },

        "audit":
            audit,

        "results":
            _json_safe(records),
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
            audit["audit_status"],
    }

    _write_json(
        manifest_path,
        manifest,
    )


# ======================================================================
# MAIN
# ======================================================================

def main(
    cfg: Optional[SweepConfig] = None,
    solver_fn: Optional[
        Callable[..., Dict[str, Any]]
    ] = None,
    allow_dummy_fallback: bool = False,
) -> List[Dict[str, Any]]:

    cfg = (
        cfg
        if cfg is not None
        else SweepConfig()
    )

    validate_config(cfg)

    if solver_fn is None:

        if allow_dummy_fallback:

            solver_fn = (
                make_dummy_spin_solver()
            )

        else:

            solver_fn = (
                run_existing_quantum_pipeline
            )

    raw_records = []

    for chi in cfg.chi_values:

        try:

            record = evaluate_single_spin(
                cfg,
                chi,
                solver_fn,
            )

            raw_records.append(
                record
            )

        except Exception as exc:

            raise RuntimeError(
                f"Échec du calcul pour chi={chi}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    final_records = (
        attach_schwarzschild_deltas(
            raw_records
        )
    )

    export_results(
        cfg,
        final_records,
    )

    return final_records


# ======================================================================
# CLI
# ======================================================================

def _build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Balayage en spin de Kerr et "
            "comparaison géométrique à Schwarzschild."
        )
    )

    parser.add_argument(
        "--dummy",
        action="store_true",
        help=(
            "Utiliser le solveur synthétique. "
            "Ce mode ne constitue pas une validation physique."
        ),
    )

    return parser


if __name__ == "__main__":

    parser = _build_parser()
    args = parser.parse_args()

    try:

        records = main(
            allow_dummy_fallback=
                args.dummy
        )

        print(
            "Balayage en spin terminé."
        )

        print(
            f"Enregistrements : {len(records)}"
        )

    except NotImplementedError as exc:

        print(
            f"Erreur d'intégration : {exc}",
            file=sys.stderr,
        )

        sys.exit(1)

    except Exception as exc:

        print(
            f"Échec : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        traceback.print_exc()

        sys.exit(2)
