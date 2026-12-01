#!/usr/bin/env python3
"""
extend_ring_singularity.py

Exploration numérique du domaine intérieur de Kerr, depuis l'intérieur
de l'horizon de Cauchy jusqu'à un cutoff positif r_end > 0.

IMPORTANT :
- Le solveur raccordé doit employer des coordonnées régulières aux horizons.
- Ce fichier ne construit pas lui-même une trajectoire de Bohm.
- r_end > 0 signifie approche de la singularité, pas traversée de r=0.
- chi=0 correspond à la singularité centrale de Schwarzschild.
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import csv
import json
import math

import numpy as np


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
# Validation et outils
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

    if not (0.0 < cfg.r_singularity_cutoff):
        raise ValueError("r_singularity_cutoff doit être strictement positif.")

    if not (0.0 < cfg.inner_horizon_offset):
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
            raise ValueError(
                f"Valeur chi invalide : {chi}. Domaine : [0, 1[."
            )

    for theta in cfg.theta_values:
        if not math.isfinite(theta) or not (0.0 <= theta <= math.pi):
            raise ValueError(
                f"Angle theta invalide : {theta}. Domaine : [0, pi]."
            )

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


def _relative_difference(reference: Any, refined: Any) -> float:
    """Différence relative symétrique entre référence et valeur raffinée."""

    if not (_is_finite_number(reference) and _is_finite_number(refined)):
        return float("nan")

    ref = float(reference)
    new = float(refined)
    scale = max(abs(ref), abs(new))

    if scale <= 1e-15:
        return 0.0

    return abs(new - ref) / scale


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
) -> None:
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
        raise ValueError(
            f"{label} : observables manquantes : {', '.join(missing)}"
        )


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

    if not math.isfinite(r):
        raise ValueError("r doit être fini.")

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
        kretschmann = 48.0 * M**2 * numerator / sigma**6

    return {
        "r": float(r),
        "theta": float(theta),
        "sigma": float(sigma),
        "delta": float(delta),
        "sin_theta": float(sin_th),
        "kretschmann": float(kretschmann),
    }


# =====================================================================
# Raccordement solveur intérieur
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
    Point de raccordement vers le solveur intérieur réel.

    Le solveur doit retourner :
      omega_conf_min
      omega_conf_max
      q_conf_asymptotic
      tau_eff_interior
      ds_eff_dsigma_exponent
      is_cauchy_regular

    Il doit documenter explicitement :
    - les coordonnées utilisées ;
    - la définition de la trajectoire ;
    - la définition de tau_eff_interior ;
    - le critère de régularité à l'horizon de Cauchy.
    """

    raise NotImplementedError(
        "Raccorder ici le solveur intérieur réel du modèle "
        "Kerr-Madelung-Bohm."
    )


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
        r_start = r_plus - cfg.inner_horizon_offset

        if not (r_end < r_start < r_plus):
            raise ValueError(
                "Domaine Schwarzschild invalide : il faut "
                "r_end < r_start < r_plus."
            )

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

    r_start = r_minus - cfg.inner_horizon_offset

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
    solver_fn: Callable[
        [InteriorDomainConfig, float, float, float, float, int],
        Dict[str, Any],
    ],
) -> Dict[str, Any]:
    domain = _compute_radial_domain(cfg, chi)

    a = chi * cfg.mass
    r_start = domain["r_start"]
    r_end = domain["r_end"]

    is_equatorial = math.isclose(
        theta,
        math.pi / 2.0,
        abs_tol=1e-9,
    )

    if chi == 0.0:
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
            "convergence_rel_err_tau": "not_computed",
        }

    inv = compute_kerr_interior_invariants(
        cfg.mass,
        chi,
        r_end,
        theta,
    )

    res_nominal = solver_fn(
        cfg,
        chi,
        theta,
        r_start,
        r_end,
        cfg.base_resolution,
    )

    res_refined = solver_fn(
        cfg,
        chi,
        theta,
        r_start,
        r_end,
        cfg.base_resolution * cfg.convergence_factor,
    )

    _validate_solver_result(res_nominal, "solveur nominal")
    _validate_solver_result(res_refined, "solveur raffiné")

    convergence: Dict[str, Any] = {}

    for key, refined_value in res_refined.items():
        nominal_value = res_nominal.get(key)

        if not (
            _is_finite_number(nominal_value)
            and _is_finite_number(refined_value)
        ):
            continue

        if key == "is_cauchy_regular":
            convergence[f"convergence_abs_err_{key}"] = abs(
                float(refined_value) - float(nominal_value)
            )
        else:
            convergence[f"convergence_rel_err_{key}"] = (
                _relative_difference(nominal_value, refined_value)
            )

    tau_error = convergence.get(
        "convergence_rel_err_tau_eff_interior",
        "not_computed",
    )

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
        **res_refined,
        **convergence,
        "convergence_rel_err_tau": tau_error,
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
                key
                for record in safe_records
                for key in record.keys()
            )
        )

        with csv_path.open(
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
            "script": "extend_ring_singularity.py",
            "config": _json_safe(asdict(cfg)),
            "record_count": len(records),
        },
        "methodological_notes": {
            "coordinate_choice": (
                "Le solveur raccordé doit employer des coordonnées "
                "régulières aux horizons, par exemple Kerr-Schild "
                "entrantes. Ce script ne réalise pas lui-même cette "
                "transformation."
            ),
            "radial_domain": (
                "Pour chi > 0, l'intégration est demandée dans "
                "r_end < r < r_-. Pour chi = 0, elle concerne "
                "l'intérieur de l'horizon extérieur de Schwarzschild."
            ),
            "topological_distinction": (
                "Pour chi > 0 et theta = pi/2, r tend vers la singularité "
                "annulaire lorsque r tend vers zéro. Hors du plan "
                "équatorial, Sigma reste positive à r=0 si a != 0. "
                "Le protocole s'arrête à r_end > 0 et ne démontre ni "
                "traversée du disque ni continuation vers r < 0."
            ),
            "trajectory_limitation": (
                "Le temps propre effectif n'a de signification physique "
                "qu'après définition explicite de la trajectoire et de "
                "la métrique ou prescription dynamique utilisée."
            ),
        },
        "unverified_hypotheses": [
            "Accessibilité effective de la singularité annulaire.",
            "Continuation régulière à travers le disque intérieur "
            "hors équateur.",
            "Stabilité non linéaire de l'horizon de Cauchy.",
            "Rétroaction du potentiel quantique sur la géométrie.",
            "La régularité numérique locale ne démontre pas une "
            "régularité globale.",
        ],
        "results": safe_records,
    }

    json_path = out_dir / "ring_singularity_report.json"

    with json_path.open(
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
    cfg: Optional[InteriorDomainConfig] = None,
    solver_fn: Callable[
        [InteriorDomainConfig, float, float, float, float, int],
        Dict[str, Any],
    ] = run_interior_quantum_extension,
) -> List[Dict[str, Any]]:
    cfg = cfg or InteriorDomainConfig()
    validate_config(cfg)

    records = [
        evaluate_interior_point(cfg, chi, theta, solver_fn)
        for chi in cfg.chi_values
        for theta in cfg.theta_values
    ]

    export_interior_report(cfg, records)
    return records


if __name__ == "__main__":
    main()
