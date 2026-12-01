#!/usr/bin/env python3
"""
measure_spin_effect.py

Balayage comparatif de l'effet de rotation de Kerr, chi = a/M, sur les
observables du modèle quantique de Madelung-Bohm.

Schwarzschild (chi = 0) sert uniquement de référence géométrique pour les grandeurs
ayant une définition commune dans les deux géométries.

IMPORTANT :
- Schwarzschild ne possède pas d'horizon interne r_- distinct.
- Les observables spécifiques à r_- ne sont pas artificiellement comparées à chi = 0.
- Les champs non applicables sont exportés comme valeurs nulles/vides pour préserver
  la cohérence des colonnes numériques (compatible Pandas/NumPy).
- L'étude de convergence utilise trois résolutions (N, 2N, 4N).
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import argparse
import csv
import json
import math
import sys

import numpy as np

try:
    from convergence import convergence_study
except ImportError:
    # Solution de repli locale pour permettre les tests unitaires isolés
    def convergence_study(values: List[float], refinement_ratio: float = 2.0, tolerance: float = 1e-3) -> Dict[str, Any]:
        if len(values) < 3:
            raise ValueError("Au moins trois valeurs sont requises.")
        f1, f2, f3 = float(values[-3]), float(values[-2]), float(values[-1])
        diff21 = f2 - f1
        diff32 = f3 - f2
        if abs(diff32) < 1e-15:
            return {
                "values": values,
                "observed_order": float("nan"),
                "richardson_extrapolated_value": f3,
                "fine_grid_error_estimate": 0.0,
                "fine_grid_relative_error_estimate": 0.0,
                "convergence_status": "saturated_or_stable",
            }
        if diff21 * diff32 <= 0.0:
            return {
                "values": values,
                "observed_order": float("nan"),
                "richardson_extrapolated_value": float("nan"),
                "fine_grid_error_estimate": float("nan"),
                "fine_grid_relative_error_estimate": float("nan"),
                "convergence_status": "oscillatory_non_monotonic",
            }
        p = math.log(abs(diff21 / diff32)) / math.log(refinement_ratio)
        denom = (refinement_ratio**p) - 1.0
        richardson = f3 + (f3 - f2) / denom if denom != 0.0 else f3
        err = abs(richardson - f3)
        rel_err = err / abs(richardson) if abs(richardson) > 1e-15 else float("nan")
        status = "converged_within_requested_tolerance" if rel_err <= tolerance else "converging_but_tolerance_not_reached"
        return {
            "values": values,
            "observed_order": p,
            "richardson_extrapolated_value": richardson,
            "fine_grid_error_estimate": err,
            "fine_grid_relative_error_estimate": rel_err,
            "convergence_status": status,
        }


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
# Validation et utilitaires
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

    # Validation géométrique globale : r_outer_max doit être au-delà de l'horizon extérieur
    r_plus_max = 2.0 * cfg.mass
    if cfg.r_outer_max <= r_plus_max:
        raise ValueError(f"r_outer_max ({cfg.r_outer_max}) doit être strictement supérieur à r_+ ({r_plus_max}).")

    if not cfg.chi_values:
        raise ValueError("chi_values ne peut pas être vide.")

    for chi in cfg.chi_values:
        if not math.isfinite(chi) or not (0.0 <= chi < 1.0):
            raise ValueError(f"Valeur chi invalide : {chi}. Domaine [0, 1[.")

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

    if require_inner_horizon:
        required.append("tau_eff_to_inner_margin")

    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError(f"{label} : observables manquantes : {', '.join(missing)}")

    sign_changes = result["q_sign_changes"]
    if isinstance(sign_changes, (bool, np.bool_)) or not isinstance(sign_changes, (int, np.integer)) or int(sign_changes) < 0:
        raise TypeError(f"{label} : q_sign_changes doit être un entier positif ou nul.")


# =====================================================================
# Cinématique et géométrie de Kerr
# =====================================================================

def compute_kerr_kinematics(
    M: float,
    chi: float,
    omega: float,
    m: int,
) -> Dict[str, Any]:
    if not math.isfinite(M) or M <= 0.0:
        raise ValueError("M doit être strictement positive et finie.")
    if not math.isfinite(chi) or not (0.0 <= chi < 1.0):
        raise ValueError(f"chi={chi} hors domaine sous-extrémal [0, 1[.")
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
# Raccordement solveur & Solveur synthétique
# =====================================================================

def run_existing_quantum_pipeline(
    cfg: SweepConfig,
    chi: float,
    kerr_geom: Dict[str, Any],
    resolution: int,
) -> Dict[str, Any]:
    """Point de raccordement vers la chaîne quantique Kerr-Madelung-Bohm réelle."""
    raise NotImplementedError(
        "Raccorder ici le pipeline réel de résolution quantique. "
        "Pour tester la chaîne logicielle en mode synthétique, utilisez le paramètre --dummy."
    )


def make_dummy_spin_solver() -> Callable[..., Dict[str, Any]]:
    """Solveur synthétique d'ordre 1 utilisé pour valider les balayages et exports."""
    def dummy_solver(
        cfg: SweepConfig,
        chi: float,
        kerr_geom: Dict[str, Any],
        resolution: int,
    ) -> Dict[str, Any]:
        h = 1.0 / float(resolution)
        has_inner = chi > 0.0
        return {
            "q_conf_min": -0.850 + 0.10 * h + 0.05 * chi,
            "q_conf_max": 2.100 + 0.20 * h + 0.10 * chi,
            "q_sign_changes": 2 if chi > 0.2 else 0,
            "reflection_transmission_ratio": 0.450 + 0.05 * h - 0.02 * chi,
            "tau_eff_to_inner_margin": (1.800 + 0.15 * h + 0.20 * chi) if has_inner else None,
        }
    return dummy_solver


# =====================================================================
# Évaluation d'un spin
# =====================================================================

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
        cfg.base_resolution * cfg.convergence_factor,
        cfg.base_resolution * (cfg.convergence_factor**2),
    )

    results: List[Dict[str, Any]] = []
    for res in resolutions:
        res_output = solver_fn(cfg, chi, geom, res)
        _validate_solver_result(
            res_output,
            f"solveur spin chi={chi} résolution {res}",
            require_inner_horizon=has_inner_horizon,
        )
        results.append(res_output)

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
            [float(res[key]) for res in results],
            refinement_ratio=float(cfg.convergence_factor),
        )
        for metric, value in study.items():
            if metric == "values":
                continue
            convergence_report[f"convergence_{key}_{metric}"] = value

    q_sign_values = [int(res["q_sign_changes"]) for res in results]
    q_sign_stable = (q_sign_values[0] == q_sign_values[1] == q_sign_values[2])

    if has_inner_horizon:
        tau_status = convergence_report["convergence_tau_eff_to_inner_margin_convergence_status"]
        tau_relative_error = convergence_report["convergence_tau_eff_to_inner_margin_fine_grid_relative_error_estimate"]
    else:
        tau_status = "not_applicable_no_schwarzschild_inner_horizon"
        tau_relative_error = None

    final_result = dict(results[-1])
    if not has_inner_horizon:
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
# Écarts à Schwarzschild (chi = 0)
# =====================================================================

def attach_schwarzschild_deltas(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baseline = next(
        (r for r in records if math.isclose(float(r["chi"]), 0.0, abs_tol=1e-12)),
        None,
    )
    if baseline is None:
        raise ValueError("La référence Schwarzschild chi=0 doit être incluse dans le balayage.")

    comparable_keys = ("r_plus", "kappa_plus", "omega_plus")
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

    enriched: List[Dict[str, Any]] = []
    for rec in records:
        row = dict(rec)

        for key in comparable_keys:
            val = rec.get(key)
            base_val = baseline.get(key)
            if _is_finite_number(val) and _is_finite_number(base_val):
                delta = float(val) - float(base_val)
                base_abs = abs(float(base_val))
                rel_delta = delta / base_abs if base_abs > 1e-15 else (0.0 if abs(delta) <= 1e-15 else None)
            else:
                delta = None
                rel_delta = None

            row[f"delta_{key}"] = delta
            row[f"rel_delta_{key}"] = rel_delta

        # Les observables non comparables restent à None pour maintenir un typage flottant pur
        for key in non_comparable_keys:
            row[f"delta_{key}"] = None
            row[f"rel_delta_{key}"] = None

        if math.isclose(float(rec["chi"]), 0.0, abs_tol=1e-12):
            row["schwarzschild_comparison_status"] = "reference"
        else:
            row["schwarzschild_comparison_status"] = "partial_common_geometry_only"

        enriched.append(row)

    return enriched


# =====================================================================
# Export CSV et JSON
# =====================================================================

def export_results(cfg: SweepConfig, records: List[Dict[str, Any]]) -> None:
    out_path = Path(cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    safe_records = [_json_safe(record) for record in records]
    csv_file = out_path / "spin_effect_comparison.csv"

    if safe_records:
        fieldnames = list(
            dict.fromkeys(
                key for record in safe_records for key in record.keys()
            )
        )

        with csv_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                extrasaction="raise",
                restval="",
            )
            writer.writeheader()
            for row in safe_records:
                formatted_row = {
                    k: ("" if v is None else v)
                    for k, v in row.items()
                }
                writer.writerow(formatted_row)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "script": "measure_spin_effect.py",
            "config": _json_safe(asdict(cfg)),
            "record_count": len(records),
        },
        "comparison_contract": {
            "reference": "Schwarzschild, chi=0",
            "common_geometry_observables": ["r_plus", "kappa_plus", "omega_plus"],
            "not_directly_comparable_to_schwarzschild": [
                "r_minus", "omega_minus", "kappa_minus", "kappa_minus_abs",
                "omega_rel_minus", "q_conf_min", "q_conf_max",
                "q_sign_changes", "tau_eff_to_inner_margin",
                "reflection_transmission_ratio",
            ],
            "reason": (
                "Schwarzschild ne possède pas d'horizon interne r_- distinct. "
                "Les cellules non comparables sont laissées vides (null en JSON) "
                "afin de préserver le typage flottant lors du chargement dans NumPy ou Pandas."
            ),
        },
        "results": safe_records,
    }

    report_file = out_path / "spin_effect_report.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)


# =====================================================================
# Point d'entrée
# =====================================================================

def main(
    cfg: Optional[SweepConfig] = None,
    solver_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    allow_dummy_fallback: bool = False,
) -> List[Dict[str, Any]]:
    cfg = cfg or SweepConfig()
    validate_config(cfg)

    if solver_fn is None:
        if allow_dummy_fallback:
            solver_fn = make_dummy_spin_solver()
        else:
            solver_fn = run_existing_quantum_pipeline

    raw_records = [
        evaluate_single_spin(cfg, chi, solver_fn)
        for chi in cfg.chi_values
    ]

    final_records = attach_schwarzschild_deltas(raw_records)
    export_results(cfg, final_records)
    return final_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Balayage en spin de Kerr et comparaison à Schwarzschild.")
    parser.add_argument("--dummy", action="store_true", help="Utiliser le solveur factice de test au lieu du solveur réel.")
    args = parser.parse_args()

    try:
        main(allow_dummy_fallback=args.dummy)
        print("Balayage en spin terminé avec succès.")
    except NotImplementedError as exc:
        print(f"Erreur d'intégration : {exc}", file=sys.stderr)
        sys.exit(1)
