
#!/usr/bin/env python3
"""
measure_spin_effect.py

Banc de mesure comparatif de l'effet de rotation de Kerr,
chi = a/M, sur les observables du modèle quantique de Madelung-Bohm.

Schwarzschild (chi=0) est utilisé comme référence uniquement pour les
grandeurs ayant une définition physique commune dans les deux géométries.

IMPORTANT :
- Le solveur quantique réel doit être raccordé dans
  run_existing_quantum_pipeline().
- Schwarzschild ne possède pas d'horizon interne r_- distinct.
- Les observables spécifiques à l'horizon interne de Kerr ne sont donc
  pas comparées artificiellement à une mesure Schwarzschild équivalente.
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Any

import csv
import json
import math

import numpy as np


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

@dataclass(frozen=True)
class SweepConfig:
    """Paramètres maintenus constants pendant le balayage en spin."""

    mass: float = 1.0
    theta: float = math.pi / 2.0
    omega: float = 0.5
    m_azimuthal: int = 1
    l_multipole: int = 1
    field_mass: float = 0.0

    chi_values: Tuple[float, ...] = (
        0.0, 0.05, 0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99
    )

    base_resolution: int = 2000
    convergence_factor: int = 2

    r_inner_margin: float = 1e-4
    r_outer_max: float = 50.0

    output_dir: str = "results_spin_sweep"


# =====================================================================
# 2. VALIDATION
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


def _relative_difference(reference: Any, refined: Any) -> float:
    if not (_is_finite_number(reference) and _is_finite_number(refined)):
        return float("nan")

    ref = float(reference)
    new = float(refined)

    if abs(new) <= 1e-15:
        return 0.0 if abs(ref) <= 1e-15 else float("nan")

    return abs(new - ref) / abs(new)


def _json_safe(value: Any) -> Any:
    """Convertit les objets NumPy et les valeurs non finies en JSON sûr."""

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


def _validate_solver_result(result: Dict[str, float], label: str) -> None:
    if not isinstance(result, dict):
        raise TypeError(f"{label} doit retourner un dictionnaire.")

    required = (
        "q_conf_min",
        "q_conf_max",
        "q_sign_changes",
        "tau_eff_to_inner_margin",
        "reflection_transmission_ratio",
    )

    missing = [key for key in required if key not in result]

    if missing:
        raise ValueError(
            f"{label} : observables manquantes : {', '.join(missing)}"
        )


# =====================================================================
# 3. GRANDEURS GÉOMÉTRIQUES ANALYTIQUES DE KERR
# =====================================================================

def compute_kerr_kinematics(
    M: float,
    chi: float,
    omega: float,
    m: int,
) -> Dict[str, float]:
    """
    Calcule les grandeurs géométriques exactes de Kerr.

    Convention :
      Omega_H = a / (r_H^2 + a^2) = a / (2 M r_H)

    La gravité de surface interne est fournie sous deux formes :
      kappa_minus_signed : valeur signée, négative
      kappa_minus_abs    : valeur absolue, positive

    Pour chi=0, l'horizon interne n'existe pas : les grandeurs associées
    à r_- sont représentées par NaN.
    """

    if not math.isfinite(M) or M <= 0.0:
        raise ValueError("M doit être strictement positive et finie.")

    if not math.isfinite(chi) or not (0.0 <= chi < 1.0):
        raise ValueError(f"chi={chi} hors domaine sous-extrémal [0, 1[.")

    if not math.isfinite(omega):
        raise ValueError("omega doit être finie.")

    a = chi * M
    sqrt_term = math.sqrt(M**2 - a**2)

    r_plus = M + sqrt_term
    r_minus = M - sqrt_term if chi > 0.0 else 0.0

    omega_plus = a / (2.0 * M * r_plus)

    kappa_plus = sqrt_term / (2.0 * M * r_plus)

    if r_minus > 0.0:
        omega_minus = a / (2.0 * M * r_minus)

        kappa_minus_abs = sqrt_term / (2.0 * M * r_minus)
        kappa_minus_signed = -kappa_minus_abs

        omega_rel_minus = omega - m * omega_minus
    else:
        omega_minus = float("nan")
        kappa_minus_abs = float("nan")
        kappa_minus_signed = float("nan")
        omega_rel_minus = float("nan")

    omega_rel_plus = omega - m * omega_plus

    return {
        "chi": float(chi),
        "a": float(a),
        "r_plus": float(r_plus),
        "r_minus": float(r_minus),
        "omega_plus": float(omega_plus),
        "omega_minus": float(omega_minus),
        "kappa_plus": float(kappa_plus),
        "kappa_minus": float(kappa_minus_signed),
        "kappa_minus_abs": float(kappa_minus_abs),
        "omega_rel_plus": float(omega_rel_plus),
        "omega_rel_minus": float(omega_rel_minus),
    }


# =====================================================================
# 4. ADAPTATEUR VERS LE SOLVEUR QUANTIQUE
# =====================================================================

def run_existing_quantum_pipeline(
    cfg: SweepConfig,
    chi: float,
    kerr_geom: Dict[str, float],
    resolution: int,
) -> Dict[str, float]:
    """
    Point de raccordement vers les six fichiers existants.

    Le solveur réel doit retourner au minimum :
      q_conf_min
      q_conf_max
      q_sign_changes
      tau_eff_to_inner_margin
      reflection_transmission_ratio

    Les grandeurs doivent être définies avec des conventions cohérentes
    entre les résolutions nominale et raffinée.

    Ne pas remplacer ce raccordement par une approximation inventée.
    """

    raise NotImplementedError(
        "Raccorder ici les fonctions réelles du modèle Kerr-Madelung-Bohm."
    )


# =====================================================================
# 5. ÉVALUATION D'UN POINT DU BALAYAGE
# =====================================================================

def evaluate_single_spin(
    cfg: SweepConfig,
    chi: float,
    solver_fn: Callable[
        [SweepConfig, float, Dict[str, float], int],
        Dict[str, float]
    ],
) -> Dict[str, float]:
    """Exécute les deux résolutions et mesure les écarts numériques."""

    geom = compute_kerr_kinematics(
        cfg.mass,
        chi,
        cfg.omega,
        cfg.m_azimuthal,
    )

    res_nominal = solver_fn(
        cfg, chi, geom, cfg.base_resolution
    )

    res_refined = solver_fn(
        cfg,
        chi,
        geom,
        cfg.base_resolution * cfg.convergence_factor,
    )

    _validate_solver_result(res_nominal, "solveur nominal")
    _validate_solver_result(res_refined, "solveur raffiné")

    convergence = {}

    for key, refined_value in res_refined.items():
        nominal_value = res_nominal.get(key)

        if not (
            _is_finite_number(nominal_value)
            and _is_finite_number(refined_value)
        ):
            continue

        if key == "q_sign_changes":
            # Nombre entier de changements de signe : comparaison absolue.
            convergence["convergence_abs_err_q_sign_changes"] = abs(
                float(refined_value) - float(nominal_value)
            )
        else:
            convergence[f"convergence_rel_err_{key}"] = (
                _relative_difference(nominal_value, refined_value)
            )

    tau_error = convergence.get(
        "convergence_rel_err_tau_eff_to_inner_margin",
        float("nan"),
    )

    return {
        **geom,
        **res_refined,
        **convergence,
        "convergence_rel_err_tau": tau_error,
        "solver_status": "completed",
        "resolution_nominal": cfg.base_resolution,
        "resolution_refined": (
            cfg.base_resolution * cfg.convergence_factor
        ),
    }


# =====================================================================
# 6. COMPARAISON AVEC SCHWARZSCHILD
# =====================================================================

def attach_schwarzschild_deltas(
    records: List[Dict[str, float]]
) -> List[Dict[str, float]]:
    """
    Calcule les écarts à Schwarzschild pour les seules grandeurs
    ayant une définition commune dans les deux géométries.

    r_plus et kappa_plus sont comparables.

    Les observables propres à l'horizon interne de Kerr ne sont pas
    comparées artificiellement à chi=0.
    """

    baseline = next(
        (
            record for record in records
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

    # Grandeurs géométriques possédant une définition commune.
    comparable_keys = (
        "r_plus",
        "kappa_plus",
        "omega_plus",
    )

    # Grandeurs dont la référence Schwarzschild est inexistante
    # ou physiquement non équivalente dans ce protocole.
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
            value = rec.get(key, float("nan"))
            base_value = baseline.get(key, float("nan"))

            if _is_finite_number(value) and _is_finite_number(base_value):
                delta = float(value) - float(base_value)

                if abs(float(base_value)) > 1e-15:
                    rel_delta = delta / abs(float(base_value))
                else:
                    rel_delta = (
                        0.0 if abs(delta) <= 1e-15 else float("nan")
                    )
            else:
                delta = float("nan")
                rel_delta = float("nan")

            row[f"delta_{key}"] = delta
            row[f"rel_delta_{key}"] = rel_delta

        for key in non_comparable_keys:
            row[f"delta_{key}"] = float("nan")
            row[f"rel_delta_{key}"] = float("nan")

        if math.isclose(
            float(rec["chi"]), 0.0, abs_tol=1e-12
        ):
            row["schwarzschild_comparison_status"] = "reference"
        else:
            row["schwarzschild_comparison_status"] = (
                "partial_common_geometry_only"
            )

        enriched.append(row)

    return enriched


# =====================================================================
# 7. EXPORT CSV ET JSON
# =====================================================================

def export_results(
    cfg: SweepConfig,
    records: List[Dict[str, float]]
) -> None:
    """Exporte les données et les limites méthodologiques."""

    out_path = Path(cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    safe_records = [_json_safe(record) for record in records]

    csv_file = out_path / "spin_effect_comparison.csv"

    if safe_records:
        fieldnames = list(dict.fromkeys(
            key for record in safe_records for key in record.keys()
        ))

        with csv_file.open(
            "w", newline="", encoding="utf-8"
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
            "reference_paper": (
                "Cheriyodathillathu et al., "
                "Phys. Lett. B 1033 C, 141160 (2026)"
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
        "epistemic_boundaries": {
            "computed_domain": (
                "Le domaine radial effectivement calculé dépend du "
                "solveur raccordé. Le contrat initial vise le voisinage "
                "de l'horizon interne de Kerr."
            ),
            "unverified_hypotheses": [
                "Accessibilité effective de la singularité annulaire de Kerr.",
                "Stabilité non linéaire de l'horizon de Cauchy.",
                "Effet d'une rétroaction conforme sur la mass inflation.",
                "Validité globale du rapport réflexion/transmission "
                "en régime superradiant.",
            ],
        },
        "results": safe_records,
    }

    report_file = out_path / "spin_effect_report.json"

    with report_file.open("w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


# =====================================================================
# 8. POINT D'ENTRÉE
# =====================================================================

def main(
    cfg: Optional[SweepConfig] = None,
    solver_fn: Callable[
        [SweepConfig, float, Dict[str, float], int],
        Dict[str, float]
    ] = run_existing_quantum_pipeline,
) -> List[Dict[str, float]]:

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
