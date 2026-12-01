#!/usr/bin/env python3
"""
extend_ring_singularity.py

Exploration numérique du domaine intérieur de Kerr, depuis l'intérieur
de l'horizon de Cauchy jusqu'à un cutoff radial positif r_end > 0.

IMPORTANT :
- Le solveur raccordé doit employer des coordonnées régulières aux horizons.
- Ce fichier analyse la structure conforme effective et ne trace pas
  directement les géodésiques ou trajectoires bohmiennes complètes.
- r_end > 0 correspond à l'approche de la singularité sans traversée de r = 0.
- chi = 0 correspond à la géométrie de Schwarzschild sous l'horizon des événements.
- L'étude de convergence utilise trois résolutions (N, 2N, 4N) avec
  convergence_factor=2 par défaut.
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
        0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99,
    )

    r_singularity_cutoff: float = 1e-5
    inner_horizon_offset: float = 1e-4
    base_resolution: int = 4000
    convergence_factor: int = 2
    output_dir: str = "results_ring_singularity"


# =====================================================================
# Validation et outils numériques
# =====================================================================

def validate_config(cfg: InteriorDomainConfig) -> None:
    if not math.isfinite(cfg.mass) or cfg.mass <= 0.0:
        raise ValueError("mass doit être strictement positive et finie.")

    if not math.isfinite(cfg.omega):
        raise ValueError("omega doit être finie.")

    if not math.isfinite(cfg.field_mass) or cfg.field_mass < 0.0:
        raise ValueError("field_mass doit être positive ou nulle.")

    if cfg.m_azimuthal < 0:
        raise ValueError("m_azimuthal doit être positif ou nul.")

    if cfg.l_multipole < 0:
        raise ValueError("l_multipole doit être positif ou nul.")

    if not math.isfinite(cfg.r_singularity_cutoff) or cfg.r_singularity_cutoff <= 0.0:
        raise ValueError("r_singularity_cutoff doit être strictement positif.")

    if not math.isfinite(cfg.inner_horizon_offset) or cfg.inner_horizon_offset <= 0.0:
        raise ValueError("inner_horizon_offset doit être strictement positif.")

    if cfg.base_resolution < 2:
        raise ValueError("base_resolution doit être >= 2.")

    if cfg.convergence_factor < 2:
        raise ValueError("convergence_factor doit être >= 2.")

    if not cfg.chi_values:
        raise ValueError("chi_values ne peut pas être vide.")

    if not cfg.theta_values:
        raise ValueError("theta_values ne peut pas être vide.")

    for chi in cfg.chi_values:
        if not math.isfinite(chi) or not (0.0 <= chi < 1.0):
            raise ValueError(f"Valeur chi invalide : {chi}. Domaine : [0, 1[.")

    for theta in cfg.theta_values:
        if not math.isfinite(theta) or not (0.0 <= theta <= math.pi):
            raise ValueError(f"Angle theta invalide : {theta}. Domaine : [0, pi].")

    if len(set(cfg.chi_values)) != len(cfg.chi_values):
        raise ValueError("chi_values contient des doublons.")

    if len(set(cfg.theta_values)) != len(cfg.theta_values):
        raise ValueError("theta_values contient des doublons.")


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


def _validate_solver_result(result: Dict[str, Any], label: str) -> None:
    if not isinstance(result, dict):
        raise TypeError(f"{label} doit retourner un dictionnaire.")

    required = (
        "omega_conf_min",
        "omega_conf_max",
        "q_conf_asymptotic",
        "tau_eff_interior",
        "ds_eff_dsigma_exponent",
        "is_cauchy_regular",
    )

    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError(f"{label} : observables manquantes : {', '.join(missing)}")

    if not isinstance(result["is_cauchy_regular"], (bool, np.bool_)):
        raise TypeError(f"{label} : is_cauchy_regular doit être un booléen.")


# =====================================================================
# Invariants géométriques de Kerr
# =====================================================================

def compute_kerr_interior_invariants(
    M: float,
    chi: float,
    r: float,
    theta: float,
) -> Dict[str, float]:
    if not math.isfinite(M) or M <= 0.0:
        raise ValueError("M doit être strictement positive et finie.")
    if not math.isfinite(chi) or not (0.0 <= chi < 1.0):
        raise ValueError("chi doit appartenir à [0, 1[.")
    if not math.isfinite(r) or r < 0.0:
        raise ValueError("r doit être fini et positif ou nul.")
    if not math.isfinite(theta) or not (0.0 <= theta <= math.pi):
        raise ValueError("theta doit appartenir à [0, pi].")

    a = chi * M
    cos_th = math.cos(theta)
    sin_th = math.sin(theta)

    sigma = r**2 + a**2 * cos_th**2
    delta = r**2 - 2.0 * M * r + a**2

    if sigma == 0.0:
        kretschmann = float("inf")
    else:
        ac = a * cos_th
        numerator = (
            r**6
            - 15.0 * r**4 * ac**2
            + 15.0 * r**2 * ac**4
            - ac**6
        )
        kretschmann = 48.0 * (M**2) * numerator / (sigma**6)

    return {
        "r": float(r),
        "theta": float(theta),
        "sigma": float(sigma),
        "delta": float(delta),
        "sin_theta": float(sin_th),
        "kretschmann": float(kretschmann),
    }


# =====================================================================
# Raccordement solveur intérieur & Solveur synthétique
# =====================================================================

def run_interior_quantum_extension(
    cfg: InteriorDomainConfig,
    chi: float,
    theta: float,
    r_start: float,
    r_end: float,
    resolution: int,
) -> Dict[str, Any]:
    """
    Point de raccordement vers le solveur intérieur physique réel.
    """
    raise NotImplementedError(
        "Raccorder ici le solveur intérieur réel du modèle Kerr-Madelung-Bohm. "
        "Pour tester la chaîne logicielle en mode synthétique, utilisez le paramètre --dummy."
    )


def make_dummy_interior_solver() -> Callable[..., Dict[str, Any]]:
    """Solveur synthétique d'ordre 1 utilisé pour valider la chaîne d'intégration logicielle."""
    def dummy_solver(
        cfg: InteriorDomainConfig,
        chi: float,
        theta: float,
        r_start: float,
        r_end: float,
        resolution: int,
    ) -> Dict[str, Any]:
        h = 1.0 / float(resolution)
        return {
            "omega_conf_min": 0.125 + 0.05 * h,
            "omega_conf_max": 1.450 + 0.10 * h,
            "q_conf_asymptotic": -1.020 - 0.20 * h,
            "tau_eff_interior": 2.500 + 0.35 * h,
            "ds_eff_dsigma_exponent": -0.985 + 0.02 * h,
            "is_cauchy_regular": True,
        }
    return dummy_solver


# =====================================================================
# Domaine radial et évaluation
# =====================================================================

def _compute_radial_domain(
    cfg: InteriorDomainConfig,
    chi: float,
) -> Dict[str, Any]:
    r_end = cfg.r_singularity_cutoff

    if math.isclose(chi, 0.0, abs_tol=1e-12):
        r_plus = 2.0 * cfg.mass
        # Réduction de l'offset si nécessaire pour rester à l'intérieur
        offset = min(cfg.inner_horizon_offset, 0.5 * (r_plus - r_end))
        r_start = r_plus - offset

        if not (r_end < r_start < r_plus):
            raise ValueError("Domaine Schwarzschild invalide : il faut r_end < r_start < r_plus.")

        return {
            "r_plus": r_plus,
            "r_minus": None,
            "r_start": r_start,
            "r_end": r_end,
            "domain_status": "schwarzschild_inside_event_horizon",
        }

    sqrt_term = math.sqrt(cfg.mass**2 - (chi * cfg.mass)**2)
    r_plus = cfg.mass + sqrt_term
    r_minus = cfg.mass - sqrt_term

    # Protection adaptative pour faible spin : offset dynamique si r_- est très proche de 0
    available_interval = r_minus - r_end
    if available_interval <= 0.0:
        return {
            "r_plus": r_plus,
            "r_minus": r_minus,
            "r_start": None,
            "r_end": r_end,
            "domain_status": "invalid_inner_horizon_interval",
        }

    effective_offset = min(cfg.inner_horizon_offset, 0.1 * available_interval)
    r_start = r_minus - effective_offset

    if not (r_end < r_start < r_minus):
        return {
            "r_plus": r_plus,
            "r_minus": r_minus,
            "r_start": r_start,
            "r_end": r_end,
            "domain_status": "invalid_inner_horizon_interval",
        }

    return {
        "r_plus": r_plus,
        "r_minus": r_minus,
        "r_start": r_start,
        "r_end": r_end,
        "domain_status": "inside_inner_horizon",
    }


def evaluate_interior_point(
    cfg: InteriorDomainConfig,
    chi: float,
    theta: float,
    solver_fn: Callable[..., Dict[str, Any]],
) -> Dict[str, Any]:
    domain = _compute_radial_domain(cfg, chi)
    a = chi * cfg.mass
    r_start = domain["r_start"]
    r_end = domain["r_end"]

    is_equatorial = math.isclose(theta, math.pi / 2.0, abs_tol=1e-9)
    if math.isclose(chi, 0.0, abs_tol=1e-12):
        regime = "schwarzschild_central_singularity_approach"
    elif is_equatorial:
        regime = "kerr_ring_singularity_approach"
    else:
        regime = "kerr_off_equatorial_disk_approach"

    if domain["domain_status"] == "invalid_inner_horizon_interval":
        return {
            "chi": chi,
            "a": a,
            "r_plus": domain["r_plus"],
            "r_minus": domain["r_minus"],
            "theta": theta,
            "regime": regime,
            "r_start": r_start,
            "r_end": r_end,
            "domain_status": domain["domain_status"],
            "solver_status": "not_run_invalid_radial_interval",
            "convergence_status": "not_run",
            "resolutions_used": [],
        }

    inv = compute_kerr_interior_invariants(
        cfg.mass,
        chi,
        r_end,
        theta,
    )

    resolutions = (
        cfg.base_resolution,
        cfg.base_resolution * cfg.convergence_factor,
        cfg.base_resolution * (cfg.convergence_factor**2),
    )

    results: List[Dict[str, Any]] = []
    for res in resolutions:
        res_output = solver_fn(cfg, chi, theta, r_start, r_end, res)
        _validate_solver_result(res_output, f"solveur résolution {res}")
        results.append(res_output)

    continuous_observables = (
        "omega_conf_min",
        "omega_conf_max",
        "q_conf_asymptotic",
        "tau_eff_interior",
        "ds_eff_dsigma_exponent",
    )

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

    cauchy_values = [bool(res["is_cauchy_regular"]) for res in results]
    cauchy_stable = (cauchy_values[0] == cauchy_values[1] == cauchy_values[2])

    tau_status = convergence_report["convergence_tau_eff_interior_convergence_status"]
    tau_relative_error = convergence_report["convergence_tau_eff_interior_fine_grid_relative_error_estimate"]

    return {
        "chi": chi,
        "a": a,
        "r_plus": domain["r_plus"],
        "r_minus": domain["r_minus"],
        "theta": theta,
        "regime": regime,
        "r_start": r_start,
        "r_end": r_end,
        "domain_status": domain["domain_status"],
        "solver_status": "completed",
        "sigma_at_cutoff": inv["sigma"],
        "delta_at_cutoff": inv["delta"],
        "kretschmann_at_cutoff": inv["kretschmann"],
        **results[-1],
        "resolutions_used": list(resolutions),
        **convergence_report,
        "is_cauchy_regular_values": cauchy_values,
        "is_cauchy_regular_stable": cauchy_stable,
        "convergence_rel_err_tau": tau_relative_error,
        "convergence_status": tau_status,
    }


# =====================================================================
# Export CSV et JSON
# =====================================================================

def export_interior_report(
    cfg: InteriorDomainConfig,
    records: List[Dict[str, Any]],
) -> None:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_records = [_json_safe(record) for record in records]
    csv_path = out_dir / "ring_singularity_extension.csv"

    if safe_records:
        fieldnames = list(
            dict.fromkeys(
                key for record in safe_records for key in record.keys()
            )
        )

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                extrasaction="raise",
                restval="",
            )
            writer.writeheader()
            for row in safe_records:
                # Écriture propre : None devient une cellule vide dans le CSV
                formatted_row = {
                    k: ("" if v is None else v)
                    for k, v in row.items()
                }
                writer.writerow(formatted_row)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "script": "extend_ring_singularity.py",
            "config": _json_safe(asdict(cfg)),
            "record_count": len(records),
        },
        "methodological_notes": {
            "coordinate_choice": (
                "Le solveur raccordé doit employer des coordonnées régulières aux horizons, "
                "telles que des coordonnées de type Kerr-Schild entrantes."
            ),
            "radial_domain": (
                "Pour chi > 0, le domaine intégré est r_end < r < r_start < r_-. "
                "Pour chi = 0, le domaine est sous l'horizon extérieur de Schwarzschild."
            ),
            "convergence": (
                "L'ordre de convergence et l'extrapolation de Richardson nécessitent "
                "un régime asymptotique monotone. Sur des exposants dérivés d'ajustements, "
                "l'ordre observé peut présenter des instabilités."
            ),
        },
        "results": safe_records,
    }

    json_path = out_dir / "ring_singularity_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)


# =====================================================================
# Point d'entrée
# =====================================================================

def main(
    cfg: Optional[InteriorDomainConfig] = None,
    solver_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    allow_dummy_fallback: bool = False,
) -> List[Dict[str, Any]]:
    cfg = cfg or InteriorDomainConfig()
    validate_config(cfg)

    if solver_fn is None:
        if allow_dummy_fallback:
            solver_fn = make_dummy_interior_solver()
        else:
            solver_fn = run_interior_quantum_extension

    records = [
        evaluate_interior_point(cfg, chi, theta, solver_fn)
        for chi in cfg.chi_values
        for theta in cfg.theta_values
    ]

    export_interior_report(cfg, records)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exploration du domaine intérieur de Kerr.")
    parser.add_argument("--dummy", action="store_true", help="Utiliser le solveur factice de test au lieu du solveur réel.")
    args = parser.parse_args()

    try:
        main(allow_dummy_fallback=args.dummy)
        print("Calcul intérieur terminé avec succès.")
    except NotImplementedError as exc:
        print(f"Erreur d'intégration : {exc}", file=sys.stderr)
        sys.exit(1)
