#!/usr/bin/env python3
"""
measure_spin_effect.py

Balayage comparatif de l'effet de rotation de Kerr, chi = a/M, sur les
observables du modèle quantique de Madelung-Bohm.

Schwarzschild (chi=0) sert uniquement de référence pour les grandeurs
géométriques ayant une définition commune dans les deux géométries.

IMPORTANT :
- Schwarzschild ne possède pas d'horizon interne r_- distinct.
- Les observables propres à l'horizon interne de Kerr ne sont pas
  comparées artificiellement à Schwarzschild.
- Le solveur quantique réel doit être raccordé dans
  run_existing_quantum_pipeline().
- L'étude de convergence utilise trois résolutions : N, 2N et 4N
  lorsque convergence_factor=2.
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import csv
import json
import math

import numpy as np

from convergence import convergence_study


# =====================================================================
# Configuration
# =====================================================================

@dataclass(frozen=True)
class SweepConfig:
    mass: float = 1.0
    theta: float = math.pi / 2.0
    omega: float = 0.5
    m_azimuthal: int = 1
    l_multipole: int = 1
    field_mass: float = 0.0

    chi_values: Tuple[float, ...] = (
        0.0, 0.05, 0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
    )

    base_resolution: int = 2000
    convergence_factor: int = 2

    r_inner_margin: float = 1e-4
    r_outer_max: float = 50.0

    output_dir: str = "results_spin_sweep"


# =====================================================================
# Validation
# =====================================================================

def validate_config(cfg: SweepConfig) -> None:
    if not math.isfinite(cfg.mass) or cfg.mass <= 0.0:
        raise ValueError("mass doit être strictement positive et finie.")

    if not math.isfinite(cfg.theta) or not (0.0 <= cfg.theta <= math.pi):
        raise ValueError("theta doit appartenir à [0, pi].")

    if not math.isfinite(cfg.omega):
        raise ValueError("omega doit être finie.")

    if not math.isfinite(cfg.field_mass) or cfg.field_mass < 0.0:
        raise ValueError("field_mass doit être positive ou nulle.")

    if cfg.m_azimuthal < 0:
        raise ValueError("m_azimuthal doit être positif ou nul.")

    if cfg.l_multipole < 0:
        raise ValueError("l_multipole doit être positif ou nul.")

    if cfg.base_resolution < 2:
        raise ValueError("base_resolution doit être >= 2.")

    if cfg.convergence_factor < 2:
        raise ValueError("convergence_factor doit être >= 2.")

    if not math.isfinite(cfg.r_inner_margin) or cfg.r_inner_margin <= 0.0:
        raise ValueError("r_inner_margin doit être strictement positif.")

    if not math.isfinite(cfg.r_outer_max) or cfg.r_outer_max <= 0.0:
        raise ValueError("r_outer_max doit être strictement positif.")

    if not cfg.chi_values:
        raise ValueError("chi_values ne peut pas être vide.")

    for chi in cfg.chi_values:
        if not math.isfinite(chi) or not (0.0 <= chi < 1.0):
            raise ValueError(
                f"Valeur chi invalide : {chi}. Domaine [0, 1[."
            )

    if len(set(cfg.chi_values)) != len(cfg.chi_values):
        raise ValueError("chi_values contient des doublons.")


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, (int, str, bool)) or value is None:
        return value

    return str(value)


def _validate_solver_result(
    result: Dict[str, Any],
    label: str,
    require_inner_horizon: bool,
) -> None:
    if not isinstance(result, dict):
        raise TypeError(f"{label} doit retourner un dictionnaire.")

    required = [
        "q_conf_min",
        "q_conf_max",
        "q_sign_changes",
        "reflection_transmission_ratio",
    ]

    # Schwarzschild n'a pas d'horizon interne r_- : cette observable
    # n'est donc pas obligatoire pour chi=0.
    if require_inner_horizon:
        required.append("tau_eff_to_inner_margin")

    missing = [key for key in required if key not in result]

    if missing:
        raise ValueError(
            f"{label} : observables manquantes : {', '.join(missing)}"
        )

    sign_changes = result["q_sign_changes"]
    if (
        isinstance(sign_changes, bool)
        or not isinstance(sign_changes, (int, np.integer))
        or int(sign_changes) < 0
    ):
        raise TypeError(
            f"{label} : q_sign_changes doit être un entier positif ou nul."
        )


# =====================================================================
# Grandeurs géométriques de Kerr
# =====================================================================

def compute_kerr_kinematics(
    M: float,
    chi: float,
    omega: float,
    m: int,
) -> Dict[str, Any]:
    """
    Convention :
      Omega_H = a / (r_H² + a²) = a / (2 M r_H)
      kappa_+ = sqrt(M² - a²) / (2 M r_+)
      kappa_- = -sqrt(M² - a²) / (2 M r_-)

    Le signe de kappa_- dépend de la convention d'orientation des
    vecteurs nuls. La fonction fournit aussi sa valeur absolue.
    """

    if not math.isfinite(M) or M <= 0.0:
        raise ValueError("M doit être strictement positive et finie.")

    if not math.isfinite(chi) or not (0.0 <= chi < 1.0):
        raise ValueError(
            f"chi={chi} hors domaine sous-extrémal [0, 1[."
        )

    if not math.isfinite(omega):
        raise ValueError("omega doit être finie.")

    a = chi * M
    sqrt_term = math.sqrt(M**2 - a**2)
    r_plus = M + sqrt_term

    if chi > 0.0:
        r_minus = M - sqrt_term
    else:
        r_minus = None

    omega_plus = a / (2.0 * M * r_plus)
    kappa_plus = sqrt_term / (2.0 * M * r_plus)

    if r_minus is not None:
        omega_minus = a / (2.0 * M * r_minus)
        kappa_minus_abs = sqrt_term / (2.0 * M * r_minus)
        kappa_minus_signed = -kappa_minus_abs
        omega_rel_minus = omega - m * omega_minus
    else:
        omega_minus = None
        kappa_minus_abs = None
        kappa_minus_signed = None
        omega_rel_minus = None

    omega_rel_plus = omega - m * omega_plus

    return {
        "chi": float(chi),
        "a": float(a),
        "r_plus": float(r_plus),
        "r_minus": r_minus,
        "omega_plus": float(omega_plus),
        "omega_minus": omega_minus,
        "kappa_plus": float(kappa_plus),
        "kappa_minus": kappa_minus_signed,
        "kappa_minus_abs": kappa_minus_abs,
        "omega_rel_plus": float(omega_rel_plus),
        "omega_rel_minus": omega_rel_minus,
    }


# =====================================================================
# Raccordement solveur quantique
# =====================================================================

def run_existing_quantum_pipeline(
    cfg: SweepConfig,
    chi: float,
    kerr_geom: Dict[str, Any],
    resolution: int,
) -> Dict[str, Any]:
    """
    Point de raccordement vers les six fichiers existants.

    Pour chi > 0, le solveur doit retourner au minimum :
      q_conf_min
      q_conf_max
      q_sign_changes
      tau_eff_to_inner_margin
      reflection_transmission_ratio

    Pour chi = 0, tau_eff_to_inner_margin est non applicable, car
    Schwarzschild ne possède pas d'horizon interne distinct.

    Le solveur doit utiliser un domaine radial explicite et reproductible,
    identique aux trois résolutions sauf pour le pas/la résolution.
    """
    raise NotImplementedError(
        "Raccorder ici les fonctions réelles du modèle "
        "Kerr-Madelung-Bohm."
    )


# =====================================================================
# Évaluation d'un point du balayage
# =====================================================================

def evaluate_single_spin(
    cfg: SweepConfig,
    chi: float,
    solver_fn: Callable[
        [SweepConfig, float, Dict[str, Any], int],
        Dict[str, Any],
    ],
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
        cfg.base_resolution * cfg.convergence_factor,
        cfg.base_resolution * cfg.convergence_factor**2,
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
            f"solveur résolution {resolution}",
            require_inner_horizon=has_inner_horizon,
        )
        results.append(result)

    continuous_observables = [
        "q_conf_min",
        "q_conf_max",
        "reflection_transmission_ratio",
    ]

    if has_inner_horizon:
        continuous_observables.append("tau_eff_to_inner_margin")

    convergence_report: Dict[str, Any] = {}

    for key in continuous_observables:
        study = convergence_study(
            [result[key] for result in results],
            refinement_ratio=float(cfg.convergence_factor),
        )

        for metric, value in study.items():
            if metric == "values":
                continue
            convergence_report[f"convergence_{key}_{metric}"] = value

    q_sign_values = [
        int(result["q_sign_changes"])
        for result in results
    ]
    q_sign_stable = (
        q_sign_values[0] == q_sign_values[1] == q_sign_values[2]
    )

    if has_inner_horizon:
        tau_status = convergence_report[
            "convergence_tau_eff_to_inner_margin_convergence_status"
        ]
        tau_relative_error = convergence_report[
            "convergence_tau_eff_to_inner_margin_fine_grid_relative_error_estimate"
        ]
    else:
        tau_status = "not_applicable_no_schwarzschild_inner_horizon"
        tau_relative_error = None

    final_result = dict(results[-1])

    if not has_inner_horizon:
        # Ne pas laisser un solveur fournir par inadvertance une durée
        # « jusqu'à l'horizon interne » pour Schwarzschild.
        final_result["tau_eff_to_inner_margin"] = None

    return {
        **geom,
        **final_result,
        "resolutions_used": list(resolutions),
        **convergence_report,
        "q_sign_changes_values": q_sign_values,
        "q_sign_changes_stable": q_sign_stable,
        "convergence_rel_err_tau": tau_relative_error,
        "convergence_tau_status": tau_status,
        "solver_status": "completed",
        "r_inner_margin": cfg.r_inner_margin,
        "r_outer_max": cfg.r_outer_max,
    }


# =====================================================================
# Comparaison Schwarzschild
# =====================================================================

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
            "La référence Schwarzschild chi=0 doit être incluse."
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

    for rec in records:
        row = dict(rec)

        for key in comparable_keys:
            value = rec.get(key)
            base_value = baseline.get(key)

            if _is_finite_number(value) and _is_finite_number(base_value):
                delta = float(value) - float(base_value)
                base_abs = abs(float(base_value))

                if base_abs > 1e-15:
                    rel_delta = delta / base_abs
                else:
                    rel_delta = (
                        0.0
                        if abs(delta) <= 1e-15
                        else "not_defined_zero_reference"
                    )
            else:
                delta = "not_computed"
                rel_delta = "not_computed"

            row[f"delta_{key}"] = delta
            row[f"rel_delta_{key}"] = rel_delta

        for key in non_comparable_keys:
            row[f"delta_{key}"] = "not_applicable"
            row[f"rel_delta_{key}"] = "not_applicable"

        if math.isclose(
            float(rec["chi"]),
            0.0,
            abs_tol=1e-12,
        ):
            row["schwarzschild_comparison_status"] = "reference"
        else:
            row["schwarzschild_comparison_status"] = (
                "partial_common_geometry_only"
            )

        enriched.append(row)

    return enriched


# =====================================================================
# Export CSV et JSON
# =====================================================================

def export_results(
    cfg: SweepConfig,
    records: List[Dict[str, Any]],
) -> None:
    out_path = Path(cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    safe_records = [_json_safe(record) for record in records]
    csv_file = out_path / "spin_effect_comparison.csv"

    if safe_records:
        fieldnames = list(
            dict.fromkeys(
                key
                for record in safe_records
                for key in record.keys()
            )
        )

        with csv_file.open(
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
            writer.writerows(safe_records)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "script": "measure_spin_effect.py",
            "reference_paper_status": (
                "À vérifier avant publication ou utilisation comme "
                "référence primaire."
            ),
            "config": _json_safe(asdict(cfg)),
            "record_count": len(records),
        },
        "comparison_contract": {
            "reference": "Schwarzschild, chi=0",
            "common_geometry_observables": [
                "r_plus",
                "kappa_plus",
                "omega_plus",
            ],
            "not_directly_comparable_to_schwarzschild": [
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
            "reason": (
                "Schwarzschild ne possède pas d'horizon interne r_- "
                "distinct. Les observables évaluées près de l'horizon "
                "interne de Kerr n'ont donc pas de référence directe "
                "équivalente dans Schwarzschild."
            ),
        },
        "kappa_sign_convention": (
            "kappa_minus est négatif selon la convention d'orientation "
            "choisie. Seule kappa_minus_abs est indépendante de cette "
            "convention."
        ),
        "convergence_contract": {
            "resolutions": "N, N*convergence_factor, N*convergence_factor²",
            "method": "ordre observé sur trois grilles et extrapolation de Richardson",
            "limitation": (
                "L'ordre observé et l'estimation de Richardson supposent "
                "un régime asymptotique et une convergence monotone. "
                "Trois résolutions ne prouvent pas à elles seules "
                "l'existence de ce régime."
            ),
            "schwarzschild_inner_horizon": (
                "tau_eff_to_inner_margin est non applicable à chi=0, "
                "car Schwarzschild ne possède pas d'horizon interne "
                "distinct."
            ),
        },
        "epistemic_boundaries": {
            "computed_domain": (
                "Le domaine radial effectivement calculé dépend du "
                "solveur raccordé. Le contrat vise le voisinage de "
                "l'horizon interne de Kerr."
            ),
            "unverified_hypotheses": [
                "Accessibilité effective de la singularité annulaire.",
                "Stabilité non linéaire de l'horizon de Cauchy.",
                "Effet d'une rétroaction conforme sur la mass inflation.",
                "Validité globale du rapport réflexion/transmission "
                "en régime superradiant.",
            ],
        },
        "results": safe_records,
    }

    report_file = out_path / "spin_effect_report.json"

    with report_file.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


# =====================================================================
# Point d'entrée
# =====================================================================

def main(
    cfg: Optional[SweepConfig] = None,
    solver_fn: Callable[
        [SweepConfig, float, Dict[str, Any], int],
        Dict[str, Any],
    ] = run_existing_quantum_pipeline,
) -> List[Dict[str, Any]]:
    cfg = cfg or SweepConfig()
    validate_config(cfg)

    raw_records = [
        evaluate_single_spin(cfg, chi, solver_fn)
        for chi in cfg.chi_values
    ]

    final_records = attach_schwarzschild_deltas(raw_records)
    export_results(cfg, final_records)
    return final_records


if __name__ == "__main__":
    main()
