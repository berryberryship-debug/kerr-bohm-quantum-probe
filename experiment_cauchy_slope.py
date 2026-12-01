
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
experiment_cauchy_slope.py

Étude de sensibilité de l'exposant estimé de divergence de Cauchy.

Objectifs
---------
1. Étudier la dépendance de l'exposant estimé au spin a.
2. Étudier la dépendance à la borne radiale r_star_max.
3. Étudier la dépendance à la fraction de queue utilisée pour l'ajustement.
4. Enregistrer les diagnostics numériques de chaque intégration.
5. Conserver les échecs dans les résultats, sans interrompre toute l'expérience.
6. Exporter les résultats en CSV et les métadonnées en JSON.

Dépendances du projet
---------------------
- numpy
- kerr_radial.py
- integrate_modes.py

Dépendances standard
--------------------
- argparse
- csv
- json
- logging
- pathlib
- dataclasses
- datetime
- math
- os
- platform
- sys
- traceback

IMPORTANT
---------
Ce programme mesure la sensibilité numérique de l'estimateur
estimate_cauchy_divergence_slope().

Il ne démontre pas, à lui seul, l'existence d'une loi asymptotique
de puissance ni la validité physique de l'exposant obtenu.

Un R² élevé ne constitue pas une preuve d'asymptoticité.

Les résultats doivent être interprétés conjointement avec :
- la dérive du Wronskien ;
- le nombre de points retenus dans l'ajustement ;
- la stabilité de l'exposant selon tail_fraction ;
- la stabilité de l'exposant selon r_star_max ;
- la stabilité de l'exposant selon la résolution.

Aucune fonction physique de integrate_modes.py n'est redéfinie ici.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import platform
import sys
import traceback

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from kerr_radial import KerrParameters

from integrate_modes import (
    integrate_carter_radial,
    compute_conformal_factor_profile,
    estimate_cauchy_divergence_slope,
)


# ============================================================================
# VERSION ET CONFIGURATION
# ============================================================================

SCRIPT_VERSION = "1.0.0"

DEFAULT_SPIN_CASES = (
    (0.5, (10.0, 20.0, 35.0)),
    (0.9, (35.0, 100.0, 200.0)),
    (0.99, (35.0, 100.0, 200.0, 400.0)),
)

DEFAULT_TAIL_FRACTIONS = (0.20, 0.05)

DEFAULT_R_STAR_MIN = -35.0
DEFAULT_POINTS_PER_UNIT = 40.0

CSV_FILENAME = "cauchy_slope_results.csv"
JSON_FILENAME = "cauchy_slope_metadata.json"
LOG_FILENAME = "cauchy_slope_experiment.log"


# ============================================================================
# CONFIGURATION IMMUTABLE
# ============================================================================

@dataclass(frozen=True)
class ExperimentConfig:
    """
    Paramètres globaux de l'expérience.

    Les valeurs par défaut reproduisent le protocole initial.
    """

    spin_cases: Tuple[
        Tuple[float, Tuple[float, ...]], ...
    ] = DEFAULT_SPIN_CASES

    tail_fractions: Tuple[float, ...] = DEFAULT_TAIL_FRACTIONS

    r_star_min: float = DEFAULT_R_STAR_MIN

    points_per_unit: float = DEFAULT_POINTS_PER_UNIT

    mass: float = 1.0

    output_dir: Path = Path("results_cauchy_slope")

    overwrite: bool = True

    fail_fast: bool = False

    save_tracebacks: bool = True

    @property
    def total_cases(self) -> int:
        return sum(
            len(rmax_values) * len(self.tail_fractions)
            for _, rmax_values in self.spin_cases
        )


# ============================================================================
# VALIDATION
# ============================================================================

def validate_config(config: ExperimentConfig) -> None:
    """
    Vérifie la cohérence des paramètres avant toute intégration.
    """

    if not isinstance(config, ExperimentConfig):
        raise TypeError("config doit être une instance d'ExperimentConfig.")

    if not math.isfinite(config.mass) or config.mass <= 0:
        raise ValueError("La masse doit être finie et strictement positive.")

    if not math.isfinite(config.r_star_min):
        raise ValueError("r_star_min doit être fini.")

    if not math.isfinite(config.points_per_unit):
        raise ValueError("points_per_unit doit être fini.")

    if config.points_per_unit <= 0:
        raise ValueError("points_per_unit doit être strictement positif.")

    if not config.spin_cases:
        raise ValueError("La configuration ne contient aucun cas de spin.")

    if not config.tail_fractions:
        raise ValueError("Aucune fraction de queue n'a été définie.")

    for tail in config.tail_fractions:
        if not math.isfinite(tail):
            raise ValueError("Une fraction de queue n'est pas finie.")

        if not 0.0 < tail <= 1.0:
            raise ValueError(
                f"Fraction de queue invalide : {tail}. "
                "La valeur doit appartenir à ]0, 1]."
            )

    for spin, rmax_values in config.spin_cases:

        if not math.isfinite(spin):
            raise ValueError(f"Spin non fini : {spin}")

        if not 0.0 < spin < 1.0:
            raise ValueError(
                f"Spin invalide : {spin}. "
                "Ce protocole inter-horizon exige 0 < a/M < 1."
            )

        if not rmax_values:
            raise ValueError(
                f"Aucune borne radiale pour le spin {spin}."
            )

        for rmax in rmax_values:

            if not math.isfinite(rmax):
                raise ValueError(
                    f"Borne radiale non finie pour a={spin}."
                )

            if rmax <= config.r_star_min:
                raise ValueError(
                    f"r_star_max={rmax} doit être supérieur "
                    f"à r_star_min={config.r_star_min}."
                )

            interval = rmax - config.r_star_min

            estimated_points = int(
                config.points_per_unit * interval
            )

            if estimated_points < 20:
                raise ValueError(
                    "La résolution calculée est inférieure à 20 points "
                    f"pour a={spin}, r_star_max={rmax}."
                )

    if not isinstance(config.output_dir, Path):
        raise TypeError("output_dir doit être un objet pathlib.Path.")


# ============================================================================
# JOURNALISATION
# ============================================================================

def configure_logging(output_dir: Path) -> logging.Logger:
    """
    Configure une journalisation simultanée dans la console et dans un fichier.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("cauchy_slope_experiment")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        output_dir / LOG_FILENAME,
        mode="w",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# ============================================================================
# STRUCTURE DES RÉSULTATS
# ============================================================================

@dataclass
class ExperimentRecord:
    """
    Enregistrement d'un ajustement individuel.

    Un enregistrement est créé même lorsque l'intégration ou l'ajustement
    échoue. Les champs non disponibles restent None.
    """

    spin: float
    mass: float
    r_star_min: float
    r_star_max: float

    tail_fraction: float

    num_points_requested: Optional[int] = None

    eps_minus_final: Optional[float] = None

    wronskian_drift: Optional[float] = None

    slope: Optional[float] = None

    r2: Optional[float] = None

    n_points: Optional[int] = None

    fit_success: bool = False

    integration_success: bool = False

    profile_success: bool = False

    status: str = "not_started"

    error_stage: Optional[str] = None

    error_type: Optional[str] = None

    error_message: Optional[str] = None

    traceback_text: Optional[str] = None

    execution_seconds: Optional[float] = None


# ============================================================================
# OUTILS DE VALIDATION DES VALEURS
# ============================================================================

def safe_float(value: Any) -> Optional[float]:
    """
    Convertit une valeur en float si elle est exploitable.

    Les valeurs NaN et infinies sont converties en None pour les exports.
    """

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(result):
        return None

    return result


def safe_int(value: Any) -> Optional[int]:
    """
    Convertit une valeur numérique finie en entier.
    """

    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(numeric):
        return None

    return int(numeric)


def validate_estimator_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Vérifie la structure minimale attendue de l'estimateur.

    Les valeurs numériques sont conservées uniquement si elles sont finies.
    """

    if not isinstance(result, dict):
        raise TypeError(
            "L'estimateur doit retourner un dictionnaire."
        )

    required = ("slope", "r2", "n_points")

    missing = [
        key for key in required
        if key not in result
    ]

    if missing:
        raise KeyError(
            "Clés absentes dans le résultat de l'estimateur : "
            + ", ".join(missing)
        )

    slope = safe_float(result["slope"])
    r2 = safe_float(result["r2"])
    n_points = safe_int(result["n_points"])

    if slope is None:
        raise ValueError("L'exposant estimé n'est pas fini.")

    if r2 is None:
        raise ValueError("Le coefficient R² n'est pas fini.")

    if n_points is None or n_points < 2:
        raise ValueError(
            "Le nombre de points de l'ajustement est insuffisant."
        )

    return {
        "slope": slope,
        "r2": r2,
        "n_points": n_points,
    }


# ============================================================================
# EXÉCUTION D'UN AJUSTEMENT INDIVIDUEL
# ============================================================================

def run_single_case(
    spin: float,
    r_star_max: float,
    tail_fraction: float,
    config: ExperimentConfig,
    logger: logging.Logger,
) -> ExperimentRecord:
    """
    Exécute une intégration et un ajustement pour un cas donné.

    Les étapes sont séparées afin de conserver le diagnostic exact
    d'un éventuel échec.
    """

    import time

    start_time = time.perf_counter()

    interval = r_star_max - config.r_star_min

    num_points = max(
        20,
        int(config.points_per_unit * interval),
    )

    record = ExperimentRecord(
        spin=float(spin),
        mass=float(config.mass),
        r_star_min=float(config.r_star_min),
        r_star_max=float(r_star_max),
        tail_fraction=float(tail_fraction),
        num_points_requested=num_points,
    )

    logger.info(
        "Début | a=%.4f | r*max=%.4f | tail=%.4f | N=%d",
        spin,
        r_star_max,
        tail_fraction,
        num_points,
    )

    try:

        # --------------------------------------------------------------------
        # ÉTAPE 1 : INTÉGRATION RADIALE
        # --------------------------------------------------------------------

        try:
            params = KerrParameters(
                config.mass,
                spin,
            )

            res = integrate_carter_radial(
                params,
                r_star_min=config.r_star_min,
                r_star_max=float(r_star_max),
                num_points=num_points,
            )

            record.integration_success = True
            record.status = "integration_success"

        except Exception as exc:

            record.status = "integration_failed"
            record.error_stage = "integration"
            record.error_type = type(exc).__name__
            record.error_message = str(exc)

            if config.save_tracebacks:
                record.traceback_text = traceback.format_exc()

            logger.exception(
                "Échec intégration | a=%.4f | r*max=%.4f",
                spin,
                r_star_max,
            )

            return record

        # --------------------------------------------------------------------
        # ÉTAPE 2 : DIAGNOSTICS DE L'INTÉGRATION
        # --------------------------------------------------------------------

        try:

            eps_grid = np.asarray(
                res.eps_minus_grid,
                dtype=float,
            )

            if eps_grid.ndim != 1 or eps_grid.size == 0:
                raise ValueError(
                    "eps_minus_grid est vide ou de dimension incorrecte."
                )

            if not np.all(np.isfinite(eps_grid)):
                raise ValueError(
                    "eps_minus_grid contient des valeurs non finies."
                )

            record.eps_minus_final = safe_float(
                eps_grid[-1]
            )

            record.wronskian_drift = safe_float(
                res.wronskian_drift
            )

            if record.wronskian_drift is None:
                logger.warning(
                    "Dérive du Wronskien non exploitable | a=%.4f",
                    spin,
                )

            if record.eps_minus_final is not None:
                logger.info(
                    "Diagnostic | eps_minus_final=%.6e | drift=%s",
                    record.eps_minus_final,
                    record.wronskian_drift,
                )

        except Exception as exc:

            record.status = "diagnostic_failed"
            record.error_stage = "integration_diagnostics"
            record.error_type = type(exc).__name__
            record.error_message = str(exc)

            if config.save_tracebacks:
                record.traceback_text = traceback.format_exc()

            logger.exception(
                "Échec des diagnostics d'intégration."
            )

            return record

        # --------------------------------------------------------------------
        # ÉTAPE 3 : PROFIL DU FACTEUR CONFORME
        # --------------------------------------------------------------------

        try:

            q, q_diagnostics = compute_conformal_factor_profile(res)

            q_array = np.asarray(q, dtype=float)

            if q_array.ndim != 1:
                raise ValueError(
                    "Le profil conforme doit être un tableau unidimensionnel."
                )

            if q_array.size == 0:
                raise ValueError(
                    "Le profil conforme est vide."
                )

            if not np.any(np.isfinite(q_array)):
                raise ValueError(
                    "Le profil conforme ne contient aucune valeur finie."
                )

            record.profile_success = True
            record.status = "profile_success"

            logger.info(
                "Profil conforme calculé | nombre de points=%d",
                q_array.size,
            )

        except Exception as exc:

            record.status = "profile_failed"
            record.error_stage = "conformal_profile"
            record.error_type = type(exc).__name__
            record.error_message = str(exc)

            if config.save_tracebacks:
                record.traceback_text = traceback.format_exc()

            logger.exception(
                "Échec du calcul du profil conforme."
            )

            return record

        # --------------------------------------------------------------------
        # ÉTAPE 4 : ESTIMATION DE LA DIVERGENCE
        # --------------------------------------------------------------------

        try:

            raw_fit = estimate_cauchy_divergence_slope(
                res,
                q,
                tail_fraction=tail_fraction,
            )

            fit = validate_estimator_result(raw_fit)

            record.slope = fit["slope"]
            record.r2 = fit["r2"]
            record.n_points = fit["n_points"]

            record.fit_success = True
            record.status = "success"

            logger.info(
                "Ajustement | slope=%+.6f | R²=%.6f | n=%d",
                record.slope,
                record.r2,
                record.n_points,
            )

        except Exception as exc:

            record.status = "fit_failed"
            record.error_stage = "slope_estimation"
            record.error_type = type(exc).__name__
            record.error_message = str(exc)

            if config.save_tracebacks:
                record.traceback_text = traceback.format_exc()

            logger.exception(
                "Échec de l'estimation de la pente."
            )

            return record

        return record

    finally:

        record.execution_seconds = (
            time.perf_counter() - start_time
        )

        logger.info(
            "Fin | a=%.4f | r*max=%.4f | tail=%.4f | "
            "status=%s | durée=%.3fs",
            spin,
            r_star_max,
            tail_fraction,
            record.status,
            record.execution_seconds,
        )


# ============================================================================
# EXÉCUTION COMPLÈTE
# ============================================================================

def run_experiment(
    config: ExperimentConfig,
    logger: logging.Logger,
) -> List[ExperimentRecord]:
    """
    Exécute tous les cas prévus.

    Un échec individuel ne bloque pas les autres cas, sauf si fail_fast=True.
    """

    validate_config(config)

    records: List[ExperimentRecord] = []

    logger.info("=" * 78)
    logger.info("DÉBUT DE L'EXPÉRIENCE DE DIVERGENCE DE CAUCHY")
    logger.info("Version : %s", SCRIPT_VERSION)
    logger.info("Nombre de cas prévus : %d", config.total_cases)
    logger.info("=" * 78)

    case_index = 0

    for spin, rmax_values in config.spin_cases:

        for rmax in rmax_values:

            for tail in config.tail_fractions:

                case_index += 1

                logger.info(
                    "Cas %d/%d",
                    case_index,
                    config.total_cases,
                )

                record = run_single_case(
                    spin=spin,
                    r_star_max=rmax,
                    tail_fraction=tail,
                    config=config,
                    logger=logger,
                )

                records.append(record)

                if (
                    config.fail_fast
                    and record.status != "success"
                ):
                    logger.error(
                        "Arrêt anticipé demandé après l'échec du cas %d.",
                        case_index,
                    )

                    return records

    logger.info(
        "Expérience terminée : %d enregistrements.",
        len(records),
    )

    return records


# ============================================================================
# STATISTIQUES DE SYNTHÈSE
# ============================================================================

def build_summary(
    records: Sequence[ExperimentRecord],
) -> Dict[str, Any]:
    """
    Produit un résumé des résultats.

    La synthèse ne remplace pas les enregistrements individuels.
    """

    total = len(records)

    successful = [
        r for r in records
        if r.status == "success"
    ]

    failed = [
        r for r in records
        if r.status != "success"
    ]

    slopes = [
        r.slope
        for r in successful
        if r.slope is not None
    ]

    r2_values = [
        r.r2
        for r in successful
        if r.r2 is not None
    ]

    drift_values = [
        r.wronskian_drift
        for r in records
        if r.wronskian_drift is not None
    ]

    status_counts: Dict[str, int] = {}

    for record in records:
        status_counts[record.status] = (
            status_counts.get(record.status, 0) + 1
        )

    summary: Dict[str, Any] = {
        "total_cases": total,
        "successful_cases": len(successful),
        "failed_cases": len(failed),
        "success_rate": (
            len(successful) / total
            if total > 0
            else None
        ),
        "status_counts": status_counts,
        "slope_statistics": None,
        "r2_statistics": None,
        "wronskian_drift_statistics": None,
    }

    if slopes:
        summary["slope_statistics"] = {
            "count": len(slopes),
            "minimum": float(np.min(slopes)),
            "maximum": float(np.max(slopes)),
            "mean": float(np.mean(slopes)),
            "standard_deviation": float(np.std(slopes)),
        }

    if r2_values:
        summary["r2_statistics"] = {
            "count": len(r2_values),
            "minimum": float(np.min(r2_values)),
            "maximum": float(np.max(r2_values)),
            "mean": float(np.mean(r2_values)),
        }

    if drift_values:
        summary["wronskian_drift_statistics"] = {
            "count": len(drift_values),
            "minimum": float(np.min(drift_values)),
            "maximum": float(np.max(drift_values)),
            "mean": float(np.mean(drift_values)),
        }

    return summary


# ============================================================================
# EXPORT CSV
# ============================================================================

def export_csv(
    records: Sequence[ExperimentRecord],
    destination: Path,
) -> None:
    """
    Exporte les résultats dans un CSV.

    L'écriture passe par un fichier temporaire afin d'éviter de laisser
    un fichier final partiellement écrit en cas d'interruption.
    """

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    rows = [
        asdict(record)
        for record in records
    ]

    if rows:
        fieldnames = list(rows[0].keys())
    else:
        fieldnames = list(
            ExperimentRecord(
                spin=0.0,
                mass=1.0,
                r_star_min=0.0,
                r_star_max=1.0,
                tail_fraction=0.2,
            ).__dict__.keys()
        )

    try:

        with temporary.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
                extrasaction="raise",
            )

            writer.writeheader()

            for row in rows:
                writer.writerow(row)

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(
            temporary,
            destination,
        )

    except Exception:

        if temporary.exists():
            temporary.unlink()

        raise


# ============================================================================
# EXPORT JSON
# ============================================================================

def json_safe(value: Any) -> Any:
    """
    Convertit récursivement les objets en valeurs sérialisables JSON.
    """

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    return value


def export_metadata(
    config: ExperimentConfig,
    records: Sequence[ExperimentRecord],
    destination: Path,
) -> None:
    """
    Exporte la configuration, l'environnement et les résultats de synthèse.
    """

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "experiment": {
            "name": "Cauchy divergence slope sensitivity",
            "script_version": SCRIPT_VERSION,
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "purpose": (
                "Numerical sensitivity analysis of the "
                "model-defined Cauchy divergence slope estimator."
            ),
        },

        "configuration": asdict(config),

        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
        },

        "summary": build_summary(records),

        "interpretation_limits": [
            "A high R2 does not establish asymptotic convergence.",
            "The estimated slope depends on the selected tail fraction.",
            "The estimated slope depends on the radial endpoint.",
            "The integration resolution is not independently validated "
            "by this experiment.",
            "Wronskian drift is a numerical diagnostic, not a proof "
            "of physical validity.",
            "The experiment does not independently validate the "
            "underlying Kerr-Madelung-Bohm physical model.",
        ],

        "records": [
            asdict(record)
            for record in records
        ],
    }

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    try:

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as handle:

            json.dump(
                json_safe(payload),
                handle,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(
            temporary,
            destination,
        )

    except Exception:

        if temporary.exists():
            temporary.unlink()

        raise


# ============================================================================
# RAPPORT CONSOLE
# ============================================================================

def print_results_table(
    records: Sequence[ExperimentRecord],
) -> None:
    """
    Affiche une table lisible des résultats individuels.
    """

    header = (
        f"{'a':>6} "
        f"{'r*max':>9} "
        f"{'tail':>7} "
        f"{'eps_min':>13} "
        f"{'slope':>11} "
        f"{'R2':>9} "
        f"{'n':>6} "
        f"{'drift':>11} "
        f"{'status':>22}"
    )

    print()
    print(header)
    print("-" * len(header))

    for record in records:

        def fmt(value: Optional[float], precision: int = 4) -> str:
            if value is None:
                return "N/A"
            return f"{value:.{precision}e}"

        slope_text = (
            f"{record.slope:+.5f}"
            if record.slope is not None
            else "N/A"
        )

        r2_text = (
            f"{record.r2:.5f}"
            if record.r2 is not None
            else "N/A"
        )

        n_text = (
            str(record.n_points)
            if record.n_points is not None
            else "N/A"
        )

        print(
            f"{record.spin:6.3f} "
            f"{record.r_star_max:9.2f} "
            f"{record.tail_fraction:7.3f} "
            f"{fmt(record.eps_minus_final, 3):>13} "
            f"{slope_text:>11} "
            f"{r2_text:>9} "
            f"{n_text:>6} "
            f"{fmt(record.wronskian_drift, 3):>11} "
            f"{record.status:>22}"
        )

    print()


def print_summary(
    records: Sequence[ExperimentRecord],
) -> None:
    """
    Affiche le résumé statistique sans interprétation physique excessive.
    """

    summary = build_summary(records)

    print("=" * 72)
    print("SYNTHÈSE DE L'EXPÉRIENCE")
    print("=" * 72)

    print(
        "Cas exécutés :",
        summary["total_cases"],
    )

    print(
        "Cas réussis :",
        summary["successful_cases"],
    )

    print(
        "Cas échoués :",
        summary["failed_cases"],
    )

    print(
        "Taux de réussite :",
        summary["success_rate"],
    )

    print("\nRépartition des statuts :")

    for status, count in summary["status_counts"].items():
        print(f"  {status:<24} {count}")

    print("\nStatistiques des pentes :")
    print(
        json.dumps(
            summary["slope_statistics"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nStatistiques des R² :")
    print(
        json.dumps(
            summary["r2_statistics"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nStatistiques de dérive du Wronskien :")
    print(
        json.dumps(
            summary["wronskian_drift_statistics"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print("=" * 72)


# ============================================================================
# ARGUMENTS CLI
# ============================================================================

def parse_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Étude de sensibilité de l'exposant de divergence de Cauchy."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results_cauchy_slope"),
        help="Répertoire des exports et journaux.",
    )

    parser.add_argument(
        "--r-star-min",
        type=float,
        default=DEFAULT_R_STAR_MIN,
        help="Borne radiale initiale.",
    )

    parser.add_argument(
        "--points-per-unit",
        type=float,
        default=DEFAULT_POINTS_PER_UNIT,
        help="Nombre de points demandé par unité de r*.",
    )

    parser.add_argument(
        "--mass",
        type=float,
        default=1.0,
        help="Masse Kerr.",
    )

    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Interrompt l'expérience au premier cas échoué.",
    )

    parser.add_argument(
        "--no-tracebacks",
        action="store_true",
        help="N'enregistre pas les tracebacks dans le JSON.",
    )

    return parser.parse_args(argv)


# ============================================================================
# MAIN
# ============================================================================

def main(
    argv: Optional[Sequence[str]] = None,
) -> int:

    args = parse_args(argv)

    config = ExperimentConfig(
        spin_cases=DEFAULT_SPIN_CASES,
        tail_fractions=DEFAULT_TAIL_FRACTIONS,
        r_star_min=args.r_star_min,
        points_per_unit=args.points_per_unit,
        mass=args.mass,
        output_dir=args.output_dir,
        fail_fast=args.fail_fast,
        save_tracebacks=not args.no_tracebacks,
    )

    try:
        validate_config(config)

    except Exception as exc:
        print(
            f"Configuration invalide : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    logger = configure_logging(
        config.output_dir
    )

    logger.info("Configuration validée.")

    try:

        records = run_experiment(
            config,
            logger,
        )

        csv_path = config.output_dir / CSV_FILENAME
        json_path = config.output_dir / JSON_FILENAME

        export_csv(
            records,
            csv_path,
        )

        export_metadata(
            config,
            records,
            json_path,
        )

        print_results_table(records)
        print_summary(records)

        logger.info(
            "CSV exporté : %s",
            csv_path,
        )

        logger.info(
            "JSON exporté : %s",
            json_path,
        )

        failed = [
            record
            for record in records
            if record.status != "success"
        ]

        if failed:
            logger.warning(
                "%d cas sur %d n'ont pas abouti.",
                len(failed),
                len(records),
            )
            return 1

        logger.info(
            "Tous les cas ont été exécutés avec succès."
        )

        return 0

    except Exception:

        logger.exception(
            "Erreur fatale pendant l'expérience."
        )

        return 3


if __name__ == "__main__":
    raise SystemExit(main())
