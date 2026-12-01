#!/usr/bin/env python3
"""
measure_spin_effect.py
Banc de mesure comparatif de l'effet de rotation (Kerr, chi = a/M in [0, 0.99])
sur le couplage quantique de Madelung-Bohm, par rapport à la référence
Schwarzschild (chi = 0) de Cheriyodathillathu et al. (2026).
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import csv
import json
import math
import numpy as np


# =====================================================================
# 1. CONFIGURATION & CONTRAT EXPÉRIMENTAL
# =====================================================================

@dataclass(frozen=True)
class SweepConfig:
    """Paramètres maintenus invariants durant le balayage en spin."""
    mass: float = 1.0                     # M = 1 (unités géométriques G = c = 1)
    theta: float = math.pi / 2.0          # Angle polaire fixe (ex. plan équatorial)
    omega: float = 0.5                    # Fréquence du mode scalaire
    m_azimuthal: int = 1                  # Nombre quantique azimutal
    l_multipole: int = 1                  # Nombre quantique multipolaire
    field_mass: float = 0.0               # Masse du champ de Klein-Gordon
    chi_values: Tuple[float, ...] = (
        0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99
    )
    base_resolution: int = 2000           # Résolution nominale de la grille radiale
    convergence_factor: int = 2           # Facteur de raffinement pour contrôle d'erreur
    r_inner_margin: float = 1e-4          # Marge d'arrêt avant r_- (domaine extérieur à la singularité)
    r_outer_max: float = 50.0             # Borne asymptotique externe
    output_dir: str = "results_spin_sweep"


# =====================================================================
# 2. GRANDEURS GÉOMÉTRIQUES ANALYTIQUES DE KERR (EXACTES)
# =====================================================================

def compute_kerr_kinematics(M: float, chi: float, omega: float, m: int) -> Dict[str, float]:
    """
    Calcule les grandeurs classiques exactes de la géométrie de Kerr
    pour M fixé et chi = a / M dans [0, 1[.
    """
    if not (0.0 <= chi < 1.0):
        raise ValueError(f"Paramètre chi={chi} hors domaine sous-extrémal [0, 1[.")

    a = chi * M
    sqrt_term = math.sqrt(max(0.0, M**2 - a**2))

    r_plus = M + sqrt_term
    r_minus = M - sqrt_term if chi > 0.0 else 0.0

    # Vitesses angulaires des horizons
    omega_plus = a / (2.0 * M * r_plus)
    omega_minus = (a / (2.0 * M * r_minus)) if r_minus > 0.0 else float("nan")

    # Gravités de surface
    kappa_plus = sqrt_term / (2.0 * M * r_plus)
    kappa_minus = (sqrt_term / (2.0 * M * r_minus)) if r_minus > 0.0 else float("nan")

    # Fréquences effectives relatives aux horizons (superradiance / décalage)
    omega_rel_plus = omega - m * omega_plus
    omega_rel_minus = (omega - m * omega_minus) if r_minus > 0.0 else float("nan")

    return {
        "chi": chi,
        "a": a,
        "r_plus": r_plus,
        "r_minus": r_minus,
        "omega_plus": omega_plus,
        "omega_minus": omega_minus,
        "kappa_plus": kappa_plus,
        "kappa_minus": kappa_minus,
        "omega_rel_plus": omega_rel_plus,
        "omega_rel_minus": omega_rel_minus,
    }


# =====================================================================
# 3. ADAPTATEUR VERS LES 6 FICHIERS EXISTANTS (À CONNECTER)
# =====================================================================

def run_existing_quantum_pipeline(
    cfg: SweepConfig,
    chi: float,
    kerr_geom: Dict[str, float],
    resolution: int,
) -> Dict[str, float]:
    """
    Point d'ancrage unique vers les fonctions réelles des 6 fichiers du projet.
    Ne pas inventer d'approximation ici : brancher directement vos solveurs.
    """
    # TODO: Remplacer ce bloc par les appels exacts aux 6 fichiers existants :
    #   1. Résolution radiale/angulaire Klein-Gordon pour (M, a, theta, omega, l, m)
    #   2. Décomposition de Madelung-Bohm (amplitude R, phase S)
    #   3. Calcul du facteur conforme Omega^2(R) et du potentiel quantique Q_conf
    #   4. Détection des changements de signe de Q_conf près de r_-
    #   5. Intégration du temps propre effectif tau_eff jusqu'à r_- + r_inner_margin
    #   6. Calcul du rapport réflexion/transmission (si condition asymptotique valide)
    raise NotImplementedError(
        "Connecter les fonctions des 6 fichiers existants dans `run_existing_quantum_pipeline`."
    )


# =====================================================================
# 4. CONTRÔLE DE CONVERGENCE & ÉCARTS VS SCHWARZSCHILD (chi = 0)
# =====================================================================

def evaluate_single_spin(
    cfg: SweepConfig,
    chi: float,
    solver_fn: Callable[[SweepConfig, float, Dict[str, float], int], Dict[str, float]],
) -> Dict[str, float]:
    """Exécute la mesure pour un chi donné avec contrôle de convergence."""
    geom = compute_kerr_kinematics(cfg.mass, chi, cfg.omega, cfg.m_azimuthal)

    # Exécution à résolution nominale et résolution raffinée
    res_nominal = solver_fn(cfg, chi, geom, cfg.base_resolution)
    res_refined = solver_fn(cfg, chi, geom, cfg.base_resolution * cfg.convergence_factor)

    # Estimation de l'erreur numérique relative sur le temps propre effectif
    tau_nom = res_nominal.get("tau_eff_to_inner_margin", float("nan"))
    tau_ref = res_refined.get("tau_eff_to_inner_margin", float("nan"))
    if math.isfinite(tau_ref) and abs(tau_ref) > 1e-15:
        rel_conv_err = abs(tau_ref - tau_nom) / abs(tau_ref)
    else:
        rel_conv_err = float("nan")

    record = {**geom, **res_refined, "convergence_rel_err_tau": rel_conv_err}
    return record


def attach_schwarzschild_deltas(records: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """Calcule les écarts absolus et relatifs par rapport au cas de référence chi = 0."""
    baseline = next((r for r in records if math.isclose(r["chi"], 0.0, abs_tol=1e-12)), None)
    if baseline is None:
        raise ValueError("La référence Schwarzschild (chi = 0.0) doit être incluse dans chi_values.")

    tracked_keys = [
        "r_plus",
        "kappa_plus",
        "q_conf_min",
        "q_conf_max",
        "q_sign_changes",
        "tau_eff_to_inner_margin",
        "reflection_transmission_ratio",
    ]

    enriched: List[Dict[str, float]] = []
    for rec in records:
        row = dict(rec)
        for key in tracked_keys:
            val = rec.get(key, float("nan"))
            base_val = baseline.get(key, float("nan"))
            delta = val - base_val if (math.isfinite(val) and math.isfinite(base_val)) else float("nan")
            rel_delta = (
                delta / abs(base_val)
                if (math.isfinite(delta) and math.isfinite(base_val) and abs(base_val) > 1e-15)
                else float("nan")
            )
            row[f"delta_{key}"] = delta
            row[f"rel_delta_{key}"] = rel_delta
        enriched.append(row)

    return enriched


# =====================================================================
# 5. EXPORT CSV TRAÇABLE & RAPPORT MÉTHODOLOGIQUE
# =====================================================================

def export_results(cfg: SweepConfig, records: List[Dict[str, float]]) -> None:
    """Sauvegarde les données tabulaires (CSV) et le rapport de synthèse (JSON)."""
    out_path = Path(cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_file = out_path / "spin_effect_comparison.csv"
    if records:
        fieldnames = list(records[0].keys())
        with csv_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "reference_paper": "Cheriyodathillathu et al., Phys. Lett. B 1033 C, 141160 (2026)",
            "config": asdict(cfg),
        },
        "epistemic_boundaries": {
            "computed_domain": (
                "Évolution paramétrique de la géométrie conforme et des grandeurs "
                "de Madelung-Bohm jusqu'au voisinage de l'horizon interne r_- + margin."
            ),
            "unverified_hypotheses": [
                "Accessibilité effective de la singularité annulaire de Kerr (r = 0, theta = pi/2).",
                "Stabilité non linéaire de l'horizon de Cauchy (instabilité de mass inflation) sous rétroaction conforme.",
                "Validité globale du rapport réflexion/transmission en régime superradiant (omega < m * Omega_+)."
            ],
        },
        "summary_rows": records,
    }

    report_file = out_path / "spin_effect_report.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def main(
    cfg: Optional[SweepConfig] = None,
    solver_fn: Callable[[SweepConfig, float, Dict[str, float], int], Dict[str, float]] = run_existing_quantum_pipeline,
) -> List[Dict[str, float]]:
    cfg = cfg or SweepConfig()
    raw_records = [evaluate_single_spin(cfg, chi, solver_fn) for chi in cfg.chi_values]
    final_records = attach_schwarzschild_deltas(raw_records)
    export_results(cfg, final_records)
    return final_records


if __name__ == "__main__":
    main()
