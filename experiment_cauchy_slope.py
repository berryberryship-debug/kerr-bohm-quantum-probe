
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
experiment_cauchy_slope.py
==========================

Version : 1.1.0

Expérience numérique :
    Sensibilité de l'estimation de la pente de divergence de Cauchy
    en fonction du spin de Kerr, de l'extension radiale et de la
    fraction de queue utilisée pour l'ajustement.

Dépendances internes :
    - kerr_radial.py
    - integrate_modes.py

Dépendances externes :
    - numpy
    - scipy

Convention du spin :
    chi = a / M

    Le paramètre transmis à KerrParameters est donc :
        a_kerr = chi * M

Protocole par défaut :
    chi = 0.50 : r*_max = 10, 20, 35
    chi = 0.90 : r*_max = 35, 100, 200
    chi = 0.99 : r*_max = 35, 100, 200, 400

    Fractions de queue :
        0.20
        0.05

Limites méthodologiques :
    - Une pente ajustée n'établit pas à elle seule une loi asymptotique.
    - Un R² élevé ne constitue pas une validation physique.
    - Une variation de r*_max ne constitue pas une étude de convergence
      en résolution.
    - La dérive du Wronskien est rapportée sans seuil universel arbitraire.
    - La validité physique du modèle radial doit être auditée séparément.
    - Les diagnostics de profil ne sont pas assimilés à des preuves
      de régularité ou de singularité de l'espace-temps.

Ce script orchestre les fonctions scientifiques existantes.
Il ne remplace ni l'équation radiale ni le modèle de Kerr.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
import traceback

from dataclasses import asdict, dataclass, field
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
# CONSTANTES
# ============================================================================

SCRIPT_VERSION = "1.1.0"

CSV_FILENAME = "cauchy_slope_results.csv"
JSON_FILENAME = "cauchy_slope_metadata.json"
LOG_FILENAME = "cauchy_slope_experiment.log"

DEFAULT_SPIN_CASES = (
    (0.50, (10.0, 20.0, 35.0)),
    (0.90, (35.0, 100.0, 200.0)),
    (0.99, (35.0, 100.0, 200.0, 400.0)),
)

DEFAULT_TAIL_FRACTIONS = (0.20, 0.05)

DEFAULT_R_STAR_MIN = -35.0
DEFAULT_POINTS_PER_UNIT = 40.0
DEFAULT_MASS = 1.0

MIN_NUM_POINTS = 20

FLOAT_EPSILON = np.finfo(float).eps


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass(frozen=True)
class ExperimentConfig:
    """
    Configuration immuable de l'expérience.

    spin_cases :
        Couples (chi, r_star_max_values).

    tail_fractions :
        Fractions transmises à estimate_cauchy_divergence_slope.

    overwrite :
        Autorise ou interdit le remplacement des fichiers de sortie.

    fail_fast :
        Arrête l'expérience au premier cas échoué.

    save_tracebacks :
        Conserve les tracebacks des erreurs dans les enregistrements.
    """

    spin_cases: Tuple[
        Tuple[float, Tuple[float, ...]], ...
    ] = DEFAULT_SPIN_CASES

    tail_fractions: Tuple[float, ...] = DEFAULT_TAIL_FRACTIONS

    r_star_min: float = DEFAULT_R_STAR_MIN

    points_per_unit: float = DEFAULT_POINTS_PER_UNIT

    mass: float = DEFAULT_MASS

    output_dir: Path = Path("results_cauchy_slope")

    overwrite: bool = True

    fail_fast: bool = False

    save_tracebacks: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "output_dir",
            Path(self.output_dir),
        )


# ============================================================================
# ENREGISTREMENT D'UN CAS
# ============================================================================

@dataclass
class ExperimentRecord:
    """Résultat détaillé d'une combinaison de paramètres."""

    spin_ratio: float
    a_kerr: float
    mass: float
    r_star_min: float
    r_star_max: float
    tail_fraction: float

    requested_num_points: Optional[int] = None
    actual_num_points: Optional[int] = None

    slope: Optional[float] = None
    r2: Optional[float] = None
    n_points: Optional[int] = None

    eps_minus_endpoint: Optional[float] = None

    wronskian_drift: Optional[float] = None

    q_min: Optional[float] = None
    q_max: Optional[float] = None
    q_finite_count: Optional[int] = None
    q_nonfinite_count: Optional[int] = None

    profile_diagnostics: Optional[Dict[str, Any]] = None
    fit_diagnostics: Optional[Dict[str, Any]] = None

    elapsed_seconds: Optional[float] = None

    status: str = "pending"
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    traceback_text: Optional[str] = None

    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ).isoformat()
    )


# ============================================================================
# VALIDATION GÉNÉRALE
# ============================================================================

def require_finite(
    name: str,
    value: Any,
) -> float:
    """Convertit une valeur en float et exige sa finitude."""

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} doit être une valeur numérique."
        ) from exc

    if not math.isfinite(result):
        raise ValueError(
            f"{name} doit être fini. Valeur reçue : {value!r}"
        )

    return result


def require_positive(
    name: str,
    value: Any,
) -> float:
    result = require_finite(name, value)

    if result <= 0.0:
        raise ValueError(
            f"{name} doit être strictement positif."
        )

    return result


def require_integer(
    name: str,
    value: Any,
    minimum: int = 1,
) -> int:
    """
    Valide un entier sans tronquer silencieusement les flottants.

    3.0 est accepté.
    3.7 est refusé.
    True et False sont refusés.
    """

    if isinstance(value, bool):
        raise ValueError(
            f"{name} doit être un entier, pas un booléen."
        )

    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} doit être un entier."
        ) from exc

    if not math.isfinite(numeric):
        raise ValueError(
            f"{name} doit être fini."
        )

    if not numeric.is_integer():
        raise ValueError(
            f"{name} doit être entier, sans troncature : {value!r}"
        )

    result = int(numeric)

    if result < minimum:
        raise ValueError(
            f"{name} doit être supérieur ou égal à {minimum}."
        )

    return result


def validate_config(
    config: ExperimentConfig,
) -> None:
    """Valide intégralement la configuration."""

    if not isinstance(config, ExperimentConfig):
        raise TypeError(
            "config doit être une instance d'ExperimentConfig."
        )

    mass = require_positive(
        "mass",
        config.mass,
    )

    r_star_min = require_finite(
        "r_star_min",
        config.r_star_min,
    )

    points_per_unit = require_positive(
        "points_per_unit",
        config.points_per_unit,
    )

    if not isinstance(config.spin_cases, (tuple, list)):
        raise TypeError(
            "spin_cases doit être une séquence."
        )

    if len(config.spin_cases) == 0:
        raise ValueError(
            "spin_cases ne peut pas être vide."
        )

    seen_spins = set()

    for case_index, case in enumerate(config.spin_cases):

        if not isinstance(case, (tuple, list)) or len(case) != 2:
            raise ValueError(
                f"spin_cases[{case_index}] doit contenir "
                "(chi, r_star_max_values)."
            )

        chi = require_finite(
            f"spin_cases[{case_index}].chi",
            case[0],
        )

        if not 0.0 < chi < 1.0:
            raise ValueError(
                f"Le spin chi={chi} doit vérifier 0 < chi < 1 "
                "pour cette expérience inter-horizons."
            )

        if chi in seen_spins:
            raise ValueError(
                f"Spin dupliqué : chi={chi}."
            )

        seen_spins.add(chi)

        radial_values = case[1]

        if not isinstance(radial_values, (tuple, list)):
            raise TypeError(
                f"Les extensions radiales du cas {case_index} "
                "doivent former une séquence."
            )

        if len(radial_values) == 0:
            raise ValueError(
                f"Aucune extension radiale pour chi={chi}."
            )

        seen_radial_values = set()

        for radial_index, radial_value in enumerate(radial_values):

            rmax = require_finite(
                f"r_star_max[{case_index},{radial_index}]",
                radial_value,
            )

            if rmax <= r_star_min:
                raise ValueError(
                    f"r_star_max={rmax} doit être supérieur "
                    f"à r_star_min={r_star_min}."
                )

            if rmax in seen_radial_values:
                raise ValueError(
                    f"Extension radiale dupliquée pour chi={chi} : "
                    f"{rmax}."
                )

            seen_radial_values.add(rmax)

            interval = rmax - r_star_min

            requested_points = int(
                math.ceil(points_per_unit * interval)
            )

            if requested_points < MIN_NUM_POINTS:
                raise ValueError(
                    f"Résolution insuffisante pour chi={chi}, "
                    f"r_star_max={rmax} : {requested_points} points."
                )

    if not isinstance(config.tail_fractions, (tuple, list)):
        raise TypeError(
            "tail_fractions doit être une séquence."
        )

    if len(config.tail_fractions) == 0:
        raise ValueError(
            "tail_fractions ne peut pas être vide."
        )

    seen_tails = set()

    for index, tail in enumerate(config.tail_fractions):

        value = require_finite(
            f"tail_fractions[{index}]",
            tail,
        )

        if not 0.0 < value <= 1.0:
            raise ValueError(
                f"La fraction de queue doit vérifier 0 < f <= 1. "
                f"Valeur reçue : {value}."
            )

        if value in seen_tails:
            raise ValueError(
                f"Fraction de queue dupliquée : {value}."
            )

        seen_tails.add(value)

    if not isinstance(config.output_dir, Path):
        raise TypeError(
            "output_dir doit être un objet pathlib.Path."
        )

    if not isinstance(config.overwrite, bool):
        raise TypeError(
            "overwrite doit être booléen."
        )

    if not isinstance(config.fail_fast, bool):
        raise TypeError(
            "fail_fast doit être booléen."
        )

    if not isinstance(config.save_tracebacks, bool):
        raise TypeError(
            "save_tracebacks doit être booléen."
        )

    # Validation explicite de la masse et de la convention du spin.
    for chi, _ in config.spin_cases:
        a_kerr = chi * mass

        if not 0.0 < a_kerr < mass:
            raise ValueError(
                f"Paramètre Kerr invalide : a={a_kerr}, M={mass}."
            )


# ============================================================================
# OUTILS DE SÉRIALISATION
# ============================================================================

def json_safe(value: Any) -> Any:
    """Convertit les objets numériques et structures usuelles en JSON."""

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

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float):
        if not math.isfinite(value):
            return None

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    if hasattr(value, "__dataclass_fields__"):
        return json_safe(asdict(value))

    return repr(value)


def optional_finite_float(
    value: Any,
) -> Optional[float]:
    """Retourne None pour une valeur absente ou non finie."""

    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(result):
        return None

    return result


def safe_array(
    name: str,
    value: Any,
) -> np.ndarray:
    """Convertit un objet en tableau numérique unidimensionnel."""

    try:
        array = np.asarray(
            value,
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} ne peut pas être converti en tableau numérique."
        ) from exc

    if array.ndim != 1:
        raise ValueError(
            f"{name} doit être un tableau unidimensionnel. "
            f"Dimension reçue : {array.ndim}."
        )

    if array.size == 0:
        raise ValueError(
            f"{name} ne peut pas être vide."
        )

    return array


def validate_diagnostic_structure(
    diagnostics: Any,
) -> Dict[str, Any]:
    """
    Vérifie la structure des diagnostics du profil.

    La structure scientifique interne n'est pas imposée :
    les diagnostics sont conservés sans leur attribuer une
    signification qui ne serait pas documentée.
    """

    if diagnostics is None:
        return {
            "available": False,
            "value": None,
        }

    if isinstance(diagnostics, dict):
        return {
            "available": True,
            "value": json_safe(diagnostics),
        }

    if hasattr(diagnostics, "__dataclass_fields__"):
        return {
            "available": True,
            "value": json_safe(asdict(diagnostics)),
        }

    if isinstance(diagnostics, (list, tuple)):
        return {
            "available": True,
            "value": json_safe(diagnostics),
        }

    if isinstance(diagnostics, np.ndarray):
        return {
            "available": True,
            "value": json_safe(diagnostics),
        }

    return {
        "available": True,
        "value": repr(diagnostics),
        "representation_only": True,
    }


# ============================================================================
# VALIDATION DU PROFIL
# ============================================================================

def validate_profile(
    result: Any,
    q: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vérifie la cohérence du profil q avec la grille radiale.

    La grille est attendue sous le nom r_star_grid.
    Cette attente correspond à l'interface de ScatteringResult
    utilisée par integrate_modes.py.
    """

    if not hasattr(result, "r_star_grid"):
        raise AttributeError(
            "Le résultat d'intégration ne possède pas r_star_grid."
        )

    r_star = safe_array(
        "r_star_grid",
        result.r_star_grid,
    )

    q_array = safe_array(
        "q",
        q,
    )

    if r_star.size != q_array.size:
        raise ValueError(
            "Incompatibilité de dimensions : "
            f"r_star_grid={r_star.size}, q={q_array.size}."
        )

    if not np.all(np.isfinite(r_star)):
        raise ValueError(
            "La grille r_star contient des valeurs non finies."
        )

    differences = np.diff(r_star)

    if np.any(differences <= 0.0):
        raise ValueError(
            "La grille r_star doit être strictement croissante."
        )

    if not np.any(np.isfinite(q_array)):
        raise ValueError(
            "Le profil q ne contient aucune valeur finie."
        )

    return r_star, q_array


def validate_radial_endpoint(
    result: Any,
    requested_rmax: float,
) -> None:
    """
    Vérifie que l'intégration a atteint l'extrémité demandée.

    La tolérance sert uniquement à contrôler la représentation
    numérique de l'extrémité, pas à établir une précision physique.
    """

    r_star = safe_array(
        "r_star_grid",
        result.r_star_grid,
    )

    actual_endpoint = float(r_star[-1])

    tolerance = 1e-9 * max(
        1.0,
        abs(requested_rmax),
    )

    if not math.isclose(
        actual_endpoint,
        requested_rmax,
        rel_tol=1e-9,
        abs_tol=tolerance,
    ):
        raise ValueError(
            "L'intégration n'a pas atteint l'extrémité radiale demandée : "
            f"demandée={requested_rmax}, "
            f"obtenue={actual_endpoint}."
        )


# ============================================================================
# VALIDATION DE L'ESTIMATION
# ============================================================================

def validate_fit_result(
    fit: Any,
) -> Dict[str, Any]:
    """
    Vérifie le dictionnaire renvoyé par
    estimate_cauchy_divergence_slope.
    """

    if not isinstance(fit, dict):
        raise TypeError(
            "L'estimateur doit renvoyer un dictionnaire."
        )

    if "slope" not in fit:
        raise KeyError(
            "Le résultat de l'estimateur ne contient pas 'slope'."
        )

    if "r2" not in fit:
        raise KeyError(
            "Le résultat de l'estimateur ne contient pas 'r2'."
        )

    if "n_points" not in fit:
        raise KeyError(
            "Le résultat de l'estimateur ne contient pas 'n_points'."
        )

    slope = require_finite(
        "fit['slope']",
        fit["slope"],
    )

    r2 = require_finite(
        "fit['r2']",
        fit["r2"],
    )

    n_points = require_integer(
        "fit['n_points']",
        fit["n_points"],
        minimum=2,
    )

    if r2 < -1e-10 or r2 > 1.0 + 1e-10:
        raise ValueError(
            f"R² hors de l'intervalle attendu : {r2}."
        )

    return {
        "slope": slope,
        "r2": r2,
        "n_points": n_points,
        "raw": json_safe(fit),
    }


# ============================================================================
# JOURNALISATION
# ============================================================================

def configure_logging(
    output_dir: Path,
    overwrite: bool = True,
) -> logging.Logger:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = logging.getLogger(
        "experiment_cauchy_slope"
    )

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    log_path = output_dir / LOG_FILENAME

    if log_path.exists() and not overwrite:
        raise FileExistsError(
            f"Journal déjà existant : {log_path}"
        )

    file_mode = "w" if overwrite else "x"

    file_handler = logging.FileHandler(
        log_path,
        mode=file_mode,
        encoding="utf-8",
    )

    file_handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(
        sys.stdout
    )

    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# ============================================================================
# EXÉCUTION D'UN CAS
# ============================================================================

def run_single_case(
    config: ExperimentConfig,
    chi: float,
    r_star_max: float,
    tail_fraction: float,
    logger: logging.Logger,
) -> ExperimentRecord:
    """
    Exécute un cas :

        1. construction des paramètres de Kerr ;
        2. intégration radiale ;
        3. vérification de la grille ;
        4. calcul du profil conforme ;
        5. contrôle des diagnostics ;
        6. estimation de la pente ;
        7. conservation des diagnostics numériques.

    Les erreurs sont enregistrées dans le résultat du cas.
    """

    started = time.perf_counter()

    a_kerr = chi * config.mass

    interval = r_star_max - config.r_star_min

    requested_points = int(
        math.ceil(
            config.points_per_unit * interval
        )
    )

    record = ExperimentRecord(
        spin_ratio=chi,
        a_kerr=a_kerr,
        mass=config.mass,
        r_star_min=config.r_star_min,
        r_star_max=r_star_max,
        tail_fraction=tail_fraction,
        requested_num_points=requested_points,
    )

    logger.info(
        "Début : chi=%.6f, a=%.8g, r*_max=%.8g, tail=%.4f, N=%d",
        chi,
        a_kerr,
        r_star_max,
        tail_fraction,
        requested_points,
    )

    try:

        # --------------------------------------------------------------------
        # 1. Paramètres de Kerr
        # --------------------------------------------------------------------

        params = KerrParameters(
            config.mass,
            a_kerr,
        )

        # --------------------------------------------------------------------
        # 2. Intégration
        # --------------------------------------------------------------------

        result = integrate_carter_radial(
            params,
            r_star_min=config.r_star_min,
            r_star_max=r_star_max,
            num_points=requested_points,
        )

        # --------------------------------------------------------------------
        # 3. Vérification de la grille
        # --------------------------------------------------------------------

        validate_radial_endpoint(
            result,
            r_star_max,
        )

        r_star = safe_array(
            "r_star_grid",
            result.r_star_grid,
        )

        record.actual_num_points = int(
            r_star.size
        )

        # --------------------------------------------------------------------
        # 4. Diagnostics du Wronskien
        # --------------------------------------------------------------------

        if hasattr(result, "wronskian_drift"):

            record.wronskian_drift = (
                optional_finite_float(
                    result.wronskian_drift
                )
            )

            if record.wronskian_drift is None:
                logger.warning(
                    "Dérive du Wronskien non finie pour chi=%.4f, "
                    "r*_max=%.4f.",
                    chi,
                    r_star_max,
                )

        else:

            logger.warning(
                "Le résultat d'intégration ne fournit pas "
                "wronskian_drift."
            )

        # --------------------------------------------------------------------
        # 5. Profil conforme
        # --------------------------------------------------------------------

        profile_output = compute_conformal_factor_profile(
            result
        )

        if not isinstance(
            profile_output,
            (tuple, list),
        ):
            raise TypeError(
                "compute_conformal_factor_profile doit renvoyer "
                "(q, diagnostics)."
            )

        if len(profile_output) != 2:
            raise ValueError(
                "compute_conformal_factor_profile doit renvoyer "
                "exactement deux éléments."
            )

        q, q_diagnostics = profile_output

        r_star, q_array = validate_profile(
            result,
            q,
        )

        finite_mask = np.isfinite(q_array)

        finite_q = q_array[finite_mask]

        record.q_finite_count = int(
            np.count_nonzero(finite_mask)
        )

        record.q_nonfinite_count = int(
            q_array.size - record.q_finite_count
        )

        if finite_q.size == 0:
            raise ValueError(
                "Le profil q ne contient aucune donnée finie."
            )

        record.q_min = float(
            np.min(finite_q)
        )

        record.q_max = float(
            np.max(finite_q)
        )

        record.profile_diagnostics = (
            validate_diagnostic_structure(
                q_diagnostics
            )
        )

        if record.q_nonfinite_count > 0:
            logger.warning(
                "Profil q : %d valeur(s) non finie(s) sur %d.",
                record.q_nonfinite_count,
                q_array.size,
            )

        # --------------------------------------------------------------------
        # 6. Estimation de la pente
        # --------------------------------------------------------------------

        fit = estimate_cauchy_divergence_slope(
            result,
            q_array,
            tail_fraction=tail_fraction,
        )

        fit_data = validate_fit_result(
            fit
        )

        record.slope = fit_data["slope"]
        record.r2 = fit_data["r2"]
        record.n_points = fit_data["n_points"]
        record.fit_diagnostics = fit_data["raw"]

        # --------------------------------------------------------------------
        # 7. Dernier offset intérieur
        # --------------------------------------------------------------------

        if hasattr(result, "eps_minus_grid"):

            eps_minus = safe_array(
                "eps_minus_grid",
                result.eps_minus_grid,
            )

            if eps_minus.size != r_star.size:
                raise ValueError(
                    "eps_minus_grid et r_star_grid "
                    "n'ont pas la même longueur."
                )

            record.eps_minus_endpoint = optional_finite_float(
                eps_minus[-1]
            )

        # --------------------------------------------------------------------
        # 8. Statut
        # --------------------------------------------------------------------

        record.status = "success"

        logger.info(
            "Réussite : chi=%.4f, r*_max=%.4f, tail=%.3f, "
            "slope=%+.7g, R²=%.6f, n=%d.",
            chi,
            r_star_max,
            tail_fraction,
            record.slope,
            record.r2,
            record.n_points,
        )

    except Exception as exc:

        record.status = "failed"
        record.error_type = type(exc).__name__
        record.error_message = str(exc)

        if config.save_tracebacks:
            record.traceback_text = traceback.format_exc()

        logger.exception(
            "Échec : chi=%.6f, r*_max=%.6f, tail=%.4f.",
            chi,
            r_star_max,
            tail_fraction,
        )

    finally:

        record.elapsed_seconds = (
            time.perf_counter() - started
        )

    return record


# ============================================================================
# EXÉCUTION DE L'EXPÉRIENCE
# ============================================================================

def run_experiment(
    config: ExperimentConfig,
    logger: Optional[logging.Logger] = None,
) -> List[ExperimentRecord]:

    validate_config(config)

    if logger is None:
        logger = logging.getLogger(
            "experiment_cauchy_slope"
        )

        if not logger.handlers:
            logger.addHandler(
                logging.StreamHandler(sys.stdout)
            )

        logger.setLevel(logging.INFO)

    records: List[ExperimentRecord] = []

    total_cases = sum(
        len(radial_values) * len(config.tail_fractions)
        for _, radial_values in config.spin_cases
    )

    logger.info(
        "Début de l'expérience : %d cas prévus.",
        total_cases,
    )

    case_index = 0

    for chi, radial_values in config.spin_cases:

        for r_star_max in radial_values:

            for tail_fraction in config.tail_fractions:

                case_index += 1

                logger.info(
                    "Progression : %d/%d.",
                    case_index,
                    total_cases,
                )

                record = run_single_case(
                    config=config,
                    chi=chi,
                    r_star_max=r_star_max,
                    tail_fraction=tail_fraction,
                    logger=logger,
                )

                records.append(record)

                if (
                    config.fail_fast
                    and record.status != "success"
                ):
                    logger.error(
                        "Arrêt anticipé demandé après l'échec "
                        "du cas %d/%d.",
                        case_index,
                        total_cases,
                    )

                    return records

    logger.info(
        "Expérience terminée : %d cas enregistrés.",
        len(records),
    )

    return records


# ============================================================================
# STATISTIQUES DESCRIPTIVES
# ============================================================================

def descriptive_statistics(
    values: Sequence[Optional[float]],
) -> Optional[Dict[str, Any]]:

    finite_values = [
        float(value)
        for value in values
        if value is not None
        and math.isfinite(float(value))
    ]

    if not finite_values:
        return None

    array = np.asarray(
        finite_values,
        dtype=float,
    )

    return {
        "count": int(array.size),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "standard_deviation_population": float(
            np.std(array, ddof=0)
        ),
    }


def build_summary(
    records: Sequence[ExperimentRecord],
) -> Dict[str, Any]:

    total = len(records)

    successful = [
        record
        for record in records
        if record.status == "success"
    ]

    failed = [
        record
        for record in records
        if record.status != "success"
    ]

    status_counts: Dict[str, int] = {}

    for record in records:
        status_counts[record.status] = (
            status_counts.get(record.status, 0) + 1
        )

    slopes = [
        record.slope
        for record in successful
    ]

    r2_values = [
        record.r2
        for record in successful
    ]

    wronskian_values = [
        record.wronskian_drift
        for record in successful
    ]

    elapsed_values = [
        record.elapsed_seconds
        for record in records
    ]

    summary = {
        "total_cases": total,
        "successful_cases": len(successful),
        "failed_cases": len(failed),
        "success_rate": (
            len(successful) / total
            if total > 0
            else None
        ),
        "status_counts": status_counts,
        "slope_statistics": descriptive_statistics(
            slopes
        ),
        "r2_statistics": descriptive_statistics(
            r2_values
        ),
        "wronskian_drift_statistics": descriptive_statistics(
            wronskian_values
        ),
        "execution_time_statistics_seconds": descriptive_statistics(
            elapsed_values
        ),
        "failed_case_descriptions": [
            {
                "spin_ratio": record.spin_ratio,
                "r_star_max": record.r_star_max,
                "tail_fraction": record.tail_fraction,
                "error_type": record.error_type,
                "error_message": record.error_message,
            }
            for record in failed
        ],
    }

    grouped: Dict[str, List[Dict[str, Any]]] = {}

    for record in successful:

        key = (
            f"chi={record.spin_ratio:.8g}"
            f"|rmax={record.r_star_max:.8g}"
        )

        grouped.setdefault(
            key,
            [],
        ).append({
            "tail_fraction": record.tail_fraction,
            "slope": record.slope,
            "r2": record.r2,
            "n_points": record.n_points,
            "wronskian_drift": record.wronskian_drift,
        })

    summary["grouped_results"] = grouped

    return summary


# ============================================================================
# MÉTADONNÉES ET EMPREINTES
# ============================================================================

def source_sha256(
    module: Any,
) -> Optional[str]:

    try:
        source_path = getattr(
            module,
            "__file__",
            None,
        )

        if source_path is None:
            return None

        path = Path(source_path)

        if not path.is_file():
            return None

        digest = hashlib.sha256()

        with path.open("rb") as handle:

            for chunk in iter(
                lambda: handle.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    except (OSError, TypeError, ValueError):
        return None


def collect_environment_metadata(
    config: ExperimentConfig,
) -> Dict[str, Any]:

    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = None

    try:
        import kerr_radial
        kerr_hash = source_sha256(kerr_radial)
    except Exception:
        kerr_hash = None

    try:
        import integrate_modes
        integrate_hash = source_sha256(integrate_modes)
    except Exception:
        integrate_hash = None

    return {
        "experiment_version": SCRIPT_VERSION,
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "scipy_version": scipy_version,
        "source_sha256": {
            "kerr_radial": kerr_hash,
            "integrate_modes": integrate_hash,
        },
        "configuration": json_safe(
            asdict(config)
        ),
        "conventions": {
            "spin_parameter": "chi = a/M",
            "dimensional_kerr_parameter": "a = chi * M",
            "r_star_grid": "strictly increasing",
            "tail_fraction": (
                "passed unchanged to "
                "estimate_cauchy_divergence_slope"
            ),
        },
        "methodological_limits": [
            "A high R2 does not establish an asymptotic power law.",
            "The experiment is not a resolution convergence study.",
            "The Wronskian drift is reported without an arbitrary threshold.",
            "The physical validity of the radial equation is not "
            "established by this experiment.",
            "The Carter separation constant convention must be audited "
            "independently.",
            "Non-finite profile values are counted and not silently "
            "replaced.",
        ],
    }


# ============================================================================
# POLITIQUE DE SORTIE
# ============================================================================

def expected_output_paths(
    output_dir: Path,
) -> Tuple[Path, Path, Path]:

    return (
        output_dir / CSV_FILENAME,
        output_dir / JSON_FILENAME,
        output_dir / LOG_FILENAME,
    )


def check_output_policy(
    config: ExperimentConfig,
) -> None:

    output_dir = config.output_dir

    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(
            f"Le chemin de sortie n'est pas un répertoire : {output_dir}"
        )

    if config.overwrite:
        return

    collisions = [
        path
        for path in expected_output_paths(output_dir)
        if path.exists()
    ]

    if collisions:
        raise FileExistsError(
            "Écrasement interdit : "
            + ", ".join(str(path) for path in collisions)
        )


# ============================================================================
# EXPORT ATOMIQUE
# ============================================================================

def atomic_write_text(
    destination: Path,
    content: str,
    overwrite: bool,
) -> None:
    """
    Écriture temporaire suivie d'un remplacement atomique.

    Le fichier temporaire est créé dans le même répertoire.
    """

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Fichier existant : {destination}"
        )

    temporary = destination.with_name(
        destination.name + f".tmp.{os.getpid()}"
    )

    try:

        with temporary.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as handle:

            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Fichier apparu pendant l'export : {destination}"
            )

        os.replace(
            temporary,
            destination,
        )

    finally:

        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass


def export_csv(
    records: Sequence[ExperimentRecord],
    destination: Path,
    overwrite: bool = True,
) -> None:

    from io import StringIO

    fieldnames = list(
        ExperimentRecord.__dataclass_fields__.keys()
    )

    buffer = StringIO(
        newline=""
    )

    writer = csv.DictWriter(
        buffer,
        fieldnames=fieldnames,
        extrasaction="raise",
    )

    writer.writeheader()

    for record in records:

        row = asdict(record)

        serialized_row = {}

        for key, value in row.items():

            if isinstance(
                value,
                (dict, list, tuple),
            ):
                serialized_row[key] = json.dumps(
                    json_safe(value),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            else:
                serialized_row[key] = json_safe(value)

        writer.writerow(
            serialized_row
        )

    atomic_write_text(
        destination,
        buffer.getvalue(),
        overwrite=overwrite,
    )


def export_json(
    metadata: Dict[str, Any],
    destination: Path,
    overwrite: bool = True,
) -> None:

    content = json.dumps(
        json_safe(metadata),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )

    atomic_write_text(
        destination,
        content + "\n",
        overwrite=overwrite,
    )


# ============================================================================
# AFFICHAGE
# ============================================================================

def print_results_table(
    records: Sequence[ExperimentRecord],
) -> None:

    headers = (
        "chi",
        "a",
        "r*_max",
        "tail",
        "slope",
        "R2",
        "n",
        "Wronskien",
        "statut",
    )

    rows = []

    for record in records:

        rows.append((
            f"{record.spin_ratio:.4f}",
            f"{record.a_kerr:.5g}",
            f"{record.r_star_max:.5g}",
            f"{record.tail_fraction:.3f}",
            (
                f"{record.slope:+.7g}"
                if record.slope is not None
                else "—"
            ),
            (
                f"{record.r2:.6f}"
                if record.r2 is not None
                else "—"
            ),
            (
                str(record.n_points)
                if record.n_points is not None
                else "—"
            ),
            (
                f"{record.wronskian_drift:.3e}"
                if record.wronskian_drift is not None
                else "—"
            ),
            record.status,
        ))

    widths = [
        max(
            len(headers[index]),
            *(
                len(row[index])
                for row in rows
            ),
        )
        for index in range(len(headers))
    ]

    def format_row(
        row: Sequence[str],
    ) -> str:

        return " | ".join(
            value.ljust(widths[index])
            for index, value in enumerate(row)
        )

    print()
    print(format_row(headers))
    print(
        "-+-".join(
            "-" * width
            for width in widths
        )
    )

    for row in rows:
        print(format_row(row))

    print()


def print_summary(
    summary: Dict[str, Any],
) -> None:

    print("=" * 76)
    print("SYNTHÈSE DE L'EXPÉRIENCE")
    print("=" * 76)

    print(
        f"Cas exécutés       : {summary['total_cases']}"
    )

    print(
        f"Cas réussis        : {summary['successful_cases']}"
    )

    print(
        f"Cas échoués        : {summary['failed_cases']}"
    )

    success_rate = summary["success_rate"]

    if success_rate is not None:
        print(
            f"Taux de réussite   : {100.0 * success_rate:.2f} %"
        )

    statistics_labels = (
        ("slope_statistics", "Pentes"),
        ("r2_statistics", "R²"),
        (
            "wronskian_drift_statistics",
            "Dérive du Wronskien",
        ),
        (
            "execution_time_statistics_seconds",
            "Durée (secondes)",
        ),
    )

    for key, label in statistics_labels:

        stats = summary.get(key)

        if stats is None:
            print(
                f"{label:<24}: aucune donnée"
            )
            continue

        print(
            f"{label:<24}: "
            f"n={stats['count']}, "
            f"min={stats['minimum']:.6g}, "
            f"max={stats['maximum']:.6g}, "
            f"moyenne={stats['mean']:.6g}, "
            f"médiane={stats['median']:.6g}"
        )

    print("\nRépartition des statuts :")

    for status, count in sorted(
        summary["status_counts"].items()
    ):
        print(
            f"  {status:<32} {count}"
        )

    print("=" * 76)


# ============================================================================
# INTERFACE EN LIGNE DE COMMANDE
# ============================================================================

def parse_arguments(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Étude de sensibilité de la pente de divergence "
            "de Cauchy dans le modèle radial Kerr."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results_cauchy_slope"),
        help="Répertoire de sortie.",
    )

    parser.add_argument(
        "--r-star-min",
        type=float,
        default=DEFAULT_R_STAR_MIN,
        help="Borne inférieure de r*.",
    )

    parser.add_argument(
        "--points-per-unit",
        type=float,
        default=DEFAULT_POINTS_PER_UNIT,
        help="Densité de points par unité de r*.",
    )

    parser.add_argument(
        "--mass",
        type=float,
        default=DEFAULT_MASS,
        help="Masse Kerr M.",
    )

    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Arrêt au premier cas échoué.",
    )

    parser.add_argument(
        "--no-tracebacks",
        action="store_true",
        help="Ne pas conserver les tracebacks.",
    )

    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Refuser l'écrasement des fichiers existants.",
    )

    return parser.parse_args(argv)


def config_from_arguments(
    args: argparse.Namespace,
) -> ExperimentConfig:

    return ExperimentConfig(
        spin_cases=DEFAULT_SPIN_CASES,
        tail_fractions=DEFAULT_TAIL_FRACTIONS,
        r_star_min=args.r_star_min,
        points_per_unit=args.points_per_unit,
        mass=args.mass,
        output_dir=args.output_dir,
        overwrite=not args.no_overwrite,
        fail_fast=args.fail_fast,
        save_tracebacks=not args.no_tracebacks,
    )


# ============================================================================
# MAIN
# ============================================================================

def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    """
    Codes de retour :

        0 : tous les cas ont réussi.
        1 : au moins un cas a échoué.
        2 : configuration ou arguments invalides.
        3 : erreur d'exécution ou d'export.
    """

    try:

        args = parse_arguments(
            argv
        )

        config = config_from_arguments(
            args
        )

        validate_config(
            config
        )

        check_output_policy(
            config
        )

        config.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger = configure_logging(
            config.output_dir,
            overwrite=config.overwrite,
        )

        logger.info(
            "Version du script : %s",
            SCRIPT_VERSION,
        )

        logger.info(
            "Convention du spin : chi=a/M ; a=chi*M."
        )

        logger.info(
            "Configuration validée."
        )

        records = run_experiment(
            config,
            logger,
        )

        summary = build_summary(
            records
        )

        metadata = collect_environment_metadata(
            config
        )

        metadata["summary"] = summary

        metadata["records"] = [
            asdict(record)
            for record in records
        ]

        csv_path = (
            config.output_dir / CSV_FILENAME
        )

        json_path = (
            config.output_dir / JSON_FILENAME
        )

        export_csv(
            records,
            csv_path,
            overwrite=config.overwrite,
        )

        export_json(
            metadata,
            json_path,
            overwrite=config.overwrite,
        )

        print_results_table(
            records
        )

        print_summary(
            summary
        )

        print(
            f"\nCSV     : {csv_path.resolve()}"
        )

        print(
            f"JSON    : {json_path.resolve()}"
        )

        print(
            f"Journal : "
            f"{(config.output_dir / LOG_FILENAME).resolve()}"
        )

        if summary["failed_cases"] > 0:
            return 1

        return 0

    except (
        TypeError,
        ValueError,
        FileExistsError,
        NotADirectoryError,
    ) as exc:

        print(
            f"ERREUR DE CONFIGURATION : {exc}",
            file=sys.stderr,
        )

        return 2

    except Exception as exc:

        print(
            f"ERREUR GÉNÉRALE : "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        traceback.print_exc()

        return 3


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
