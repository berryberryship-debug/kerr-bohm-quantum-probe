#!/usr/bin/env python3
"""
extend_ring_singularity.py
Second niveau de mesure : extension du domaine d'intégration à l'intérieur
de l'horizon interne (0 < r < r_-) jusqu'au voisinage de la singularité
annulaire de Kerr (r = 0, theta = pi/2), en coordonnées régulières
de Kerr-Schild entrantes.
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
# 1. CONFIGURATION DU DOMAINE INTÉRIEUR & SINGULIER
# =====================================================================

@dataclass(frozen=True)
class InteriorDomainConfig:
    """Paramètres d'exploration du domaine intérieur (0 < r < r_-)."""
    mass: float = 1.0                     # M = 1 (unités géométriques)
    theta_values: Tuple[float, ...] = (
        math.pi / 2.0,                    # Plan équatorial : rencontre l'anneau r = 0
        math.pi / 3.0,                    # Hors plan : traverse le disque r = 0 sans singularité
    )
    omega: float = 0.5                    # Fréquence du mode
    m_azimuthal: int = 1                  # Nombre quantique azimutal
    l_multipole: int = 1                  # Nombre quantique multipolaire
    field_mass: float = 0.0               # Masse du champ scalaire
    chi_values: Tuple[float, ...] = (
        0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99
    )
    r_singularity_cutoff: float = 1e-5    # Approche minimale vers r = 0
    inner_horizon_offset: float = 1e-4    # Démarrage juste à l'intérieur de r_-
    base_resolution: int = 4000           # Grille haute densité près de Sigma -> 0
    convergence_factor: int = 2           # Raffinement pour test de convergence
    output_dir: str = "results_ring_singularity"


# =====================================================================
# 2. GÉOMÉTRIE LOCALE DE KERR-SCHILD & INVARIANTS DE COURBURE
# =====================================================================

def compute_kerr_interior_invariants(
    M: float, chi: float, r: float, theta: float
) -> Dict[str, float]:
    """
    Évalue les grandeurs géométriques exactes de Kerr en un point (r, theta)
    du domaine intérieur, sans singularité de coordonnées aux horizons.
    """
    a = chi * M
    cos_th = math.cos(theta)
    sin_th = math.sin(theta)

    # Sigma = r^2 + a^2 cos^2(theta) : s'annule uniquement sur l'anneau (r=0, theta=pi/2)
    sigma = r**2 + (a * cos_th) ** 2
    delta = r**2 - 2.0 * M * r + a**2

    # Invariant de Kretschmann exact de Kerr : K = 48 M^2 (r^6 - 15 r^4 a^2 cos^2 + 15 r^2 a^4 cos^4 - a^6 cos^6) / Sigma^6
    if sigma > 0.0:
        num = (
            r**6
            - 15.0 * (r**4) * (a * cos_th) ** 2
            + 15.0 * (r**2) * (a * cos_th) ** 4
            - (a * cos_th) ** 6
        )
        kretschmann = 48.0 * (M**2) * num / (sigma**6)
    else:
        kretschmann = float("inf")

    return {
        "r": r,
        "theta": theta,
        "sigma": sigma,
        "delta": delta,
        "sin_theta": sin_th,
        "kretschmann": kretschmann,
    }


# =====================================================================
# 3. ADAPTATEUR VERS LE SOLVEUR INTÉRIEUR (À CONNECTER)
# =====================================================================

def run_interior_quantum_extension(
    cfg: InteriorDomainConfig,
    chi: float,
    theta: float,
    r_start: float,
    r_end: float,
    resolution: int,
) -> Dict[str, float]:
    """
    Point d'ancrage vers l'extension mathématique du modèle Madelung-Bohm
    entre r_start (juste sous r_-) et r_end (voisinage de r = 0).

    Doit retourner :
      - 'omega_conf_min', 'omega_conf_max' : bornes du facteur conforme Omega^2(r, theta)
      - 'q_conf_asymptotic' : valeur/comportement de Q_conf à r_end
      - 'tau_eff_interior' : temps propre effectif accumulé de r_start à r_end
      - 'ds_eff_dsigma_exponent' : exposant effectif de divergence/régularisation vs Sigma
      - 'is_cauchy_regular' : 1.0 si l'amplitude reste régulière au passage de r_-, 0.0 sinon
    """
    raise NotImplementedError(
        "Connecter ici l'extension intérieure des fonctions de votre modèle Kerr-Madelung-Bohm."
    )


# =====================================================================
# 4. EXÉCUTION COMPARATIVE & DIAGNOSTIC D'ACCESSIBILITÉ
# =====================================================================

def evaluate_interior_point(
    cfg: InteriorDomainConfig,
    chi: float,
    theta: float,
    solver_fn: Callable[[InteriorDomainConfig, float, float, float, float, int], Dict[str, float]],
) -> Dict[str, float]:
    """Évalue le prolongement intérieur pour un couple (chi, theta)."""
    a = chi * cfg.mass
    r_minus = cfg.mass - math.sqrt(max(0.0, cfg.mass**2 - a**2)) if chi > 0.0 else 0.0

    # Pour chi = 0 (Schwarzschild), tout l'intérieur est r < 2M = r_plus
    if math.isclose(chi, 0.0, abs_tol=1e-12):
        r_start = 2.0 * cfg.mass - cfg.inner_horizon_offset
    else:
        r_start = max(cfg.r_singularity_cutoff * 10.0, r_minus - cfg.inner_horizon_offset)

    r_end = cfg.r_singularity_cutoff
    invariants_at_cutoff = compute_kerr_interior_invariants(cfg.mass, chi, r_end, theta)

    res_nom = solver_fn(cfg, chi, theta, r_start, r_end, cfg.base_resolution)
    res_ref = solver_fn(
        cfg, chi, theta, r_start, r_end, cfg.base_resolution * cfg.convergence_factor
    )

    tau_nom = res_nom.get("tau_eff_interior", float("nan"))
    tau_ref = res_ref.get("tau_eff_interior", float("nan"))
    conv_err = (
        abs(tau_ref - tau_nom) / abs(tau_ref)
        if (math.isfinite(tau_ref) and abs(tau_ref) > 1e-15)
        else float("nan")
    )

    # Classification géométrique du point d'arrivée
    is_equatorial = math.isclose(theta, math.pi / 2.0, abs_tol=1e-9)
    regime_label = "ring_singularity_approach" if (chi > 0.0 and is_equatorial) else (
        "point_singularity_approach" if chi == 0.0 else "off_equatorial_disk_crossing"
    )

    return {
        "chi": chi,
        "a": a,
        "r_minus": r_minus,
        "theta": theta,
        "regime": regime_label,
        "r_start": r_start,
        "r_end": r_end,
        "sigma_at_cutoff": invariants_at_cutoff["sigma"],
        "kretschmann_at_cutoff": invariants_at_cutoff["kretschmann"],
        **res_ref,
        "convergence_rel_err_tau": conv_err,
    }


def export_interior_report(cfg: InteriorDomainConfig, records: List[Dict[str, float]]) -> None:
    """Sauvegarde les résultats CSV et le rapport épistémique JSON."""
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "ring_singularity_extension.csv"
    if records:
        fieldnames = list(records.keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "script": "extend_ring_singularity.py",
            "config": asdict(cfg),
        },
        "methodological_notes": {
            "coordinate_choice": (
                "Les coordonnées de Boyer-Lindquist divergent sur r_+ et r_-. "
                "L'extension intérieure requiert des coordonnées entrantes régulières "
                "(Kerr-Schild ou Eddington-Finkelstein généralisées)."
            ),
            "topological_distinction": (
                "À theta = pi/2, r -> 0 atteint la singularité annulaire (Sigma -> 0). "
                "À theta != pi/2, r -> 0 traverse le disque intérieur régulier (Sigma = a^2 cos^2(theta) > 0), "
                "ouvrant l'extension analytique vers r < 0."
            ),
        },
        "results": records,
    }

    json_path = out_dir / "ring_singularity_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def main(
    cfg: Optional[InteriorDomainConfig] = None,
    solver_fn: Callable[[InteriorDomainConfig, float, float, float, float, int], Dict[str, float]] = run_interior_quantum_extension,
) -> List[Dict[str, float]]:
    cfg = cfg or InteriorDomainConfig()
    records = [
        evaluate_interior_point(cfg, chi, theta, solver_fn)
        for chi in cfg.chi_values
        for theta in cfg.theta_values
    ]
    export_interior_report(cfg, records)
    return records


if __name__ == "__main__":
    main()
