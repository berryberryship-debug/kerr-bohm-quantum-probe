
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_resonance.py
=================

Version : 2.1.0

Scan spectral fin autour de la fréquence critique de corotation
de l'horizon interne :

    omega_crit = m * Omega_H_minus
    k_minus = omega - m * Omega_H_minus

Diagnostics
-----------
1. Évolution du nombre de changements de signe de Omega².
2. Amplitude maximale de |Q/m²|.
3. Évolution du rapport d'amplitudes |A_out/A_in|.
4. Détection du régime critique k_minus -> 0.
5. Distinction entre :
       - proximité de k_minus = 0 ;
       - projection en ondes planes mal conditionnée ;
       - rapport de rétrodiffusion proche de l'unité.
6. Identification des points calculés avec une base affine.
7. Détection des intervalles échantillonnés sans changement de signe.
8. Conservation des échecs individuels dans le résultat du scan.
9. Export CSV atomique et traçable.

IMPORTANT
---------
La proximité de k_minus = 0 rend la décomposition en ondes planes
exp(± i k_minus r*) mal conditionnée.

Le solveur integrate_modes.py bascule alors vers une base affine
locale. Les coefficients affines ne sont pas des amplitudes de
diffusion indépendantes.

Un rapport |A_out/A_in| proche de 1 constitue une observation
distincte. Il ne prouve ni une transparence physique ni une
singularité de la projection.

L'absence de changements de signe de Omega² dans un échantillon
ne prouve pas l'absence de zéros entre les points.

La largeur calculée à partir des fréquences échantillonnées est
une largeur brute de résolution spectrale, pas une largeur
physique démontrée.

Domaine
-------
Le modèle inter-horizons exige :

    0 < a/M < 1

Le cas Schwarzschild a/M = 0 est exclu.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from kerr_radial import KerrParameters
from integrate_modes import (
    K_MINUS_AFFINE_THRESHOLD,
    compute_conformal_factor_profile,
    integrate_carter_radial,
)


# ============================================================================
# VERSION ET SEUILS
# ============================================================================

MODULE_VERSION = "2.1.0"

# Seuil de proximité critique conservé comme paramètre de diagnostic.
K_MINUS_SINGULAR = 1e-6

# Écart absolu au rapport unitaire considéré comme proche de 1.
RATIO_NEAR_ONE = 1e-3

# Seuil numérique pour le comptage des changements de signe.
ZERO_ATOL = 1e-12

# Seuil minimal de validité d'un profil.
MIN_FINITE_PROFILE_FRACTION = 0.95


# ============================================================================
# STRUCTURE DES RÉSULTATS
# ============================================================================

@dataclass(frozen=True)
class ResonancePoint:
    """
    Résultat d'un calcul à une fréquence donnée.

    Les champs historiques sont conservés.

    Champs complémentaires
    -----------------------
    projection_ill_conditioned :
        Indique que la projection plane est effectuée trop près
        du régime k_minus = 0, selon le seuil affine du solveur.

    reflection_ratio_near_unity :
        Indique que le rapport d'amplitudes est proche de 1.
        Cette observation ne signifie pas que la projection est
        mal conditionnée.

    asymptotic_basis :
        'plane_wave', 'affine' ou 'unavailable'.

    status :
        'success' ou 'failed'.

    finite_profile_fraction :
        Fraction de points où Q/m² et Omega² sont simultanément
        finis.

    error_message :
        Message associé à un échec individuel.
    """

    omega: float
    k_minus: float
    reflection_ratio: float
    n_zeros_omega_sq: int
    max_abs_Q_over_m2: float

    near_critical: bool = False
    projection_suspect: bool = False

    projection_ill_conditioned: bool = False
    reflection_ratio_near_unity: bool = False

    asymptotic_basis: str = "unavailable"
    projection_status: str = "not_evaluated"

    finite_profile_fraction: float = float("nan")

    solver_success: bool = False
    status: str = "failed"
    error_message: str = ""


# ============================================================================
# VALIDATION
# ============================================================================

def _finite_float(value: object, name: str) -> float:
    """Convertit en float et refuse les valeurs non finies."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"{name} doit être un nombre réel, pas un booléen."
        )

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            f"{name} doit être numérique."
        ) from exc

    if not math.isfinite(result):
        raise ValueError(
            f"{name} doit être fini."
        )

    return result


def _integer(
    value: object,
    name: str,
    minimum: Optional[int] = None,
) -> int:
    """Valide un entier sans accepter un booléen."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"{name} doit être un entier."
        )

    if not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} doit être un entier."
        )

    result = int(value)

    if minimum is not None and result < minimum:
        raise ValueError(
            f"{name} doit être >= {minimum}."
        )

    return result


def _validate_modes(l: int, m: int) -> Tuple[int, int]:
    """Vérifie les contraintes |m| <= l."""
    l = _integer(l, "l", minimum=0)
    m = _integer(m, "m")

    if abs(m) > l:
        raise ValueError(
            f"Les modes doivent satisfaire |m| <= l : "
            f"l={l}, m={m}."
        )

    return l, m


def _validate_scan_parameters(
    spin: float,
    l: int,
    m: int,
    n_freqs: int,
    span: float,
    r_star_min: float,
    r_star_max: float,
    num_points: int,
    theta: float,
    densify_factor: float,
) -> Tuple[
    float,
    int,
    int,
    int,
    float,
    float,
    float,
    int,
    float,
    float,
]:
    """Valide l'ensemble des paramètres avant le scan."""

    spin = _finite_float(spin, "spin")

    if not (0.0 < spin < 1.0):
        raise ValueError(
            "Le scan inter-horizons exige 0 < spin < 1. "
            "Le cas spin=0 est exclu."
        )

    l, m = _validate_modes(l, m)

    n_freqs = _integer(
        n_freqs,
        "n_freqs",
        minimum=3,
    )

    span = _finite_float(span, "span")

    if span <= 0.0:
        raise ValueError(
            "span doit être strictement positif."
        )

    r_star_min = _finite_float(
        r_star_min,
        "r_star_min",
    )

    r_star_max = _finite_float(
        r_star_max,
        "r_star_max",
    )

    if r_star_min >= r_star_max:
        raise ValueError(
            "r_star_min doit être inférieur à r_star_max."
        )

    num_points = _integer(
        num_points,
        "num_points",
        minimum=20,
    )

    theta = _finite_float(
        theta,
        "theta",
    )

    if not (0.0 <= theta <= np.pi):
        raise ValueError(
            "theta doit appartenir à [0, pi]."
        )

    densify_factor = _finite_float(
        densify_factor,
        "densify_factor",
    )

    if densify_factor <= 0.0:
        raise ValueError(
            "densify_factor doit être strictement positif."
        )

    return (
        spin,
        l,
        m,
        n_freqs,
        span,
        r_star_min,
        r_star_max,
        num_points,
        theta,
        densify_factor,
    )


# ============================================================================
# MAILLAGE SPECTRAL
# ============================================================================

def _adaptive_omegas(
    omega_crit: float,
    span: float,
    n_freqs: int,
    densify_factor: float = 2.5,
) -> np.ndarray:
    """
    Génère un maillage spectral densifié autour de omega_crit.

    Transformation :

        u(t) = tanh(densify_factor * t)
               / tanh(densify_factor)

        omega = omega_crit + span * u(t)

    Le maillage est symétrique autour de omega_crit.

    Avec un nombre impair de fréquences, omega_crit est explicitement
    inclus. Avec un nombre pair, il n'existe pas de point central exact.
    """
    omega_crit = _finite_float(
        omega_crit,
        "omega_crit",
    )

    span = _finite_float(
        span,
        "span",
    )

    n_freqs = _integer(
        n_freqs,
        "n_freqs",
        minimum=3,
    )

    densify_factor = _finite_float(
        densify_factor,
        "densify_factor",
    )

    if span <= 0.0:
        raise ValueError(
            "span doit être strictement positif."
        )

    if densify_factor <= 0.0:
        raise ValueError(
            "densify_factor doit être strictement positif."
        )

    t = np.linspace(
        -1.0,
        1.0,
        n_freqs,
        dtype=np.float64,
    )

    denominator = np.tanh(
        densify_factor
    )

    if denominator == 0.0 or not np.isfinite(denominator):
        raise FloatingPointError(
            "Normalisation tanh non valide."
        )

    u = (
        np.tanh(densify_factor * t)
        / denominator
    )

    omegas = (
        omega_crit
        + span * u
    )

    if not np.all(np.isfinite(omegas)):
        raise FloatingPointError(
            "Le maillage spectral contient des valeurs non finies."
        )

    if not np.all(np.diff(omegas) > 0.0):
        raise ArithmeticError(
            "Le maillage spectral n'est pas strictement croissant."
        )

    return omegas


def _uniform_omegas(
    omega_crit: float,
    span: float,
    n_freqs: int,
) -> np.ndarray:
    """Construit un maillage spectral uniforme."""
    omega_crit = _finite_float(
        omega_crit,
        "omega_crit",
    )

    span = _finite_float(
        span,
        "span",
    )

    n_freqs = _integer(
        n_freqs,
        "n_freqs",
        minimum=3,
    )

    if span <= 0.0:
        raise ValueError(
            "span doit être strictement positif."
        )

    result = np.linspace(
        omega_crit - span,
        omega_crit + span,
        n_freqs,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Le maillage spectral uniforme n'est pas fini."
        )

    return result


# ============================================================================
# COMPTAGE DES CHANGEMENTS DE SIGNE
# ============================================================================

def _count_zeros(
    arr: np.ndarray,
    atol: float = ZERO_ATOL,
) -> int:
    """
    Compte les changements de signe échantillonnés.

    Convention :
    - les valeurs non finies séparent les segments ;
    - les valeurs |x| <= atol sont traitées comme des zéros ;
    - les zéros sont ignorés dans le comptage ;
    - aucun changement de signe n'est compté à travers une lacune ;
    - un zéro tangent sans changement de signe n'est pas compté.

    Le résultat ne constitue pas un comptage mathématique exact
    des racines de la fonction continue.
    """
    atol = _finite_float(
        atol,
        "atol",
    )

    if atol < 0.0:
        raise ValueError(
            "atol doit être positif ou nul."
        )

    values = np.asarray(
        arr,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(
            "arr doit être un tableau unidimensionnel."
        )

    if values.size < 2:
        return 0

    finite = np.isfinite(values)
    indices = np.flatnonzero(finite)

    if indices.size < 2:
        return 0

    # Construire les segments finis contigus.
    segments: List[Tuple[int, int]] = []

    start = int(indices[0])
    previous = int(indices[0])

    for raw_index in indices[1:]:
        index = int(raw_index)

        if index != previous + 1:
            segments.append(
                (start, previous + 1)
            )
            start = index

        previous = index

    segments.append(
        (start, previous + 1)
    )

    total = 0

    for start, stop in segments:
        segment = values[start:stop]

        if segment.size < 2:
            continue

        signs = np.sign(segment)

        signs[
            np.abs(segment) <= atol
        ] = 0.0

        nonzero_signs = signs[
            signs != 0.0
        ]

        if nonzero_signs.size < 2:
            continue

        total += int(
            np.count_nonzero(
                np.diff(nonzero_signs) != 0.0
            )
        )

    return int(total)


# ============================================================================
# CALCUL D'UN POINT SPECTRAL
# ============================================================================

def _evaluate_frequency(
    params: KerrParameters,
    omega: float,
    l: int,
    m: int,
    r_star_min: float,
    r_star_max: float,
    num_points: int,
    theta: float,
) -> ResonancePoint:
    """
    Exécute l'intégration radiale et les diagnostics pour une fréquence.

    Une erreur individuelle est convertie en résultat 'failed'.
    Le message d'erreur est conservé pour l'export et l'audit.

    Les erreurs de validation globale sont traitées avant l'appel
    à cette fonction.
    """
    omega = float(omega)

    omega_crit = (
        m * params.omega_H_minus
    )

    k_minus_expected = (
        omega - omega_crit
    )

    try:
        res = integrate_carter_radial(
            params=params,
            omega=omega,
            l=l,
            m=m,
            r_star_min=r_star_min,
            r_star_max=r_star_max,
            num_points=num_points,
        )

        Q_m2, omega_sq = compute_conformal_factor_profile(
            res,
            theta=theta,
        )

        Q_m2 = np.asarray(
            Q_m2,
            dtype=np.float64,
        )

        omega_sq = np.asarray(
            omega_sq,
            dtype=np.float64,
        )

        if Q_m2.ndim != 1 or omega_sq.ndim != 1:
            raise ValueError(
                "Les profils conformes doivent être unidimensionnels."
            )

        if len(Q_m2) != len(omega_sq):
            raise ValueError(
                "Les profils Q/m² et Omega² n'ont pas la même longueur."
            )

        if len(Q_m2) != len(res.r_star_grid):
            raise ValueError(
                "La longueur des profils conformes ne correspond "
                "pas à celle de la grille radiale."
            )

        finite_q = np.isfinite(Q_m2)
        finite_omega = np.isfinite(omega_sq)

        jointly_finite = (
            finite_q
            & finite_omega
        )

        finite_fraction = float(
            np.mean(jointly_finite)
        )

        if not np.any(finite_q):
            raise FloatingPointError(
                "Le profil Q/m² ne contient aucune valeur finie."
            )

        if not np.any(finite_omega):
            raise FloatingPointError(
                "Le profil Omega² ne contient aucune valeur finie."
            )

        # Le maximum est calculé sur les valeurs effectivement finies.
        # Il ne remplace pas les valeurs manquantes par zéro.
        max_q = float(
            np.max(
                np.abs(Q_m2[finite_q])
            )
        )

        n_zeros = _count_zeros(
            omega_sq,
            atol=ZERO_ATOL,
        )

        k_minus = float(res.k_minus)

        # Vérification de cohérence de k_minus.
        if not np.isclose(
            k_minus,
            k_minus_expected,
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ArithmeticError(
                "Incohérence entre k_minus retourné par le solveur "
                "et omega - m*Omega_H_minus."
            )

        k_abs = abs(k_minus)

        near_critical = bool(
            k_abs < K_MINUS_SINGULAR
        )

        # La projection est considérée comme mal conditionnée
        # lorsque le solveur utilise encore la base plane à proximité
        # du seuil où la base affine devient nécessaire.
        #
        # Si le solveur a effectivement basculé vers la base affine,
        # le rapport de diffusion est indisponible : on ne le traite
        # pas comme une projection plane calculée.
        projection_ill_conditioned = bool(
            res.asymptotic_basis == "plane_wave"
            and k_abs < K_MINUS_AFFINE_THRESHOLD
        )

        ratio_finite = bool(
            np.isfinite(res.reflection_ratio)
        )

        reflection_ratio_near_unity = bool(
            ratio_finite
            and abs(res.reflection_ratio - 1.0)
            < RATIO_NEAR_ONE
        )

        # Le drapeau historique projection_suspect est conservé.
        # Il désigne maintenant uniquement le mauvais conditionnement
        # de la projection, et non le rapport proche de l'unité.
        projection_suspect = (
            projection_ill_conditioned
        )

        return ResonancePoint(
            omega=omega,
            k_minus=k_minus,
            reflection_ratio=float(res.reflection_ratio),
            n_zeros_omega_sq=int(n_zeros),
            max_abs_Q_over_m2=max_q,

            near_critical=near_critical,
            projection_suspect=projection_suspect,

            projection_ill_conditioned=(
                projection_ill_conditioned
            ),
            reflection_ratio_near_unity=(
                reflection_ratio_near_unity
            ),

            asymptotic_basis=str(
                res.asymptotic_basis
            ),
            projection_status=str(
                res.projection_status
            ),

            finite_profile_fraction=finite_fraction,

            solver_success=bool(
                res.solver_success
            ),
            status="success",
            error_message="",
        )

    except Exception as exc:
        # L'échec est conservé dans la série.
        # Une fréquence défaillante ne doit pas être confondue
        # avec un point sans zéro de Omega².
        return ResonancePoint(
            omega=omega,
            k_minus=float(k_minus_expected),
            reflection_ratio=float("nan"),
            n_zeros_omega_sq=-1,
            max_abs_Q_over_m2=float("nan"),

            near_critical=(
                abs(k_minus_expected) < K_MINUS_SINGULAR
            ),
            projection_suspect=False,

            projection_ill_conditioned=False,
            reflection_ratio_near_unity=False,

            asymptotic_basis="unavailable",
            projection_status="calculation_failed",

            finite_profile_fraction=float("nan"),

            solver_success=False,
            status="failed",
            error_message=(
                f"{type(exc).__name__}: {exc}"
            ),
        )


# ============================================================================
# SCAN SPECTRAL PRINCIPAL
# ============================================================================

def scan_superradiant_window(
    spin: float = 0.9,
    l: int = 1,
    m: int = 1,
    n_freqs: int = 41,
    span: float = 0.05,
    r_star_min: float = -25.0,
    r_star_max: float = 30.0,
    num_points: int = 4000,
    theta: float = np.pi / 4.0,
    adaptive: bool = True,
    densify_factor: float = 2.5,
    verbose: bool = True,
) -> List[ResonancePoint]:
    """
    Scanne la fenêtre autour de :

        omega_crit = m * Omega_H_minus

    Les résultats sont retournés par fréquence croissante.

    Chaque fréquence produit un ResonancePoint, y compris en cas
    d'échec individuel.

    Les échecs sont marqués :
        status='failed'
        n_zeros_omega_sq=-1

    La valeur -1 signifie que le comptage n'a pas été effectué.
    Elle ne signifie pas zéro changement de signe.
    """
    (
        spin,
        l,
        m,
        n_freqs,
        span,
        r_star_min,
        r_star_max,
        num_points,
        theta,
        densify_factor,
    ) = _validate_scan_parameters(
        spin=spin,
        l=l,
        m=m,
        n_freqs=n_freqs,
        span=span,
        r_star_min=r_star_min,
        r_star_max=r_star_max,
        num_points=num_points,
        theta=theta,
        densify_factor=densify_factor,
    )

    params = KerrParameters(
        M=1.0,
        a=spin,
    )

    omega_crit = float(
        m * params.omega_H_minus
    )

    if adaptive:
        omegas = _adaptive_omegas(
            omega_crit=omega_crit,
            span=span,
            n_freqs=n_freqs,
            densify_factor=densify_factor,
        )
    else:
        omegas = _uniform_omegas(
            omega_crit=omega_crit,
            span=span,
            n_freqs=n_freqs,
        )

    if verbose:
        print()
        print("=" * 118)
        print(
            f"SCAN DE RÉSONANCE — VERSION {MODULE_VERSION}"
        )
        print("=" * 118)

        print(
            f"spin a/M                    : {spin:.8f}"
        )
        print(
            f"l, m                         : {l}, {m}"
        )
        print(
            f"Omega_H_minus                : "
            f"{params.omega_H_minus:.12e}"
        )
        print(
            f"omega_crit                   : "
            f"{omega_crit:.12e}"
        )

        print(
            f"fenêtre spectrale            : "
            f"[{omega_crit - span:.9f}, "
            f"{omega_crit + span:.9f}]"
        )

        print(
            f"nombre de fréquences         : {n_freqs}"
        )

        print(
            f"maillage adaptatif           : {adaptive}"
        )

        if adaptive:
            print(
                f"facteur de densification     : "
                f"{densify_factor:.6g}"
            )

        print(
            f"seuil proximité critique     : "
            f"{K_MINUS_SINGULAR:.3e}"
        )

        print(
            f"seuil base affine            : "
            f"{K_MINUS_AFFINE_THRESHOLD:.3e}"
        )

        print(
            f"seuil rapport proche de 1    : "
            f"{RATIO_NEAR_ONE:.3e}"
        )

        print(
            f"grille radiale               : "
            f"{num_points} points"
        )

        print(
            f"theta                        : "
            f"{theta:.10f} rad"
        )

        print("-" * 118)

        print(
            " idx |       omega       |       k_minus      | "
            " |Aout/Ain| | zéros | max|Q/m²| | base       | statut"
        )

        print("-" * 118)

    results: List[ResonancePoint] = []

    for index, omega_value in enumerate(omegas):
        point = _evaluate_frequency(
            params=params,
            omega=float(omega_value),
            l=l,
            m=m,
            r_star_min=r_star_min,
            r_star_max=r_star_max,
            num_points=num_points,
            theta=theta,
        )

        results.append(point)

        if verbose:
            ratio_text = (
                f"{point.reflection_ratio:10.5f}"
                if np.isfinite(point.reflection_ratio)
                else "       N/A"
            )

            if point.n_zeros_omega_sq >= 0:
                zeros_text = f"{point.n_zeros_omega_sq:5d}"
            else:
                zeros_text = "  N/A"

            max_q_text = (
                f"{point.max_abs_Q_over_m2:10.3e}"
                if np.isfinite(point.max_abs_Q_over_m2)
                else "       N/A"
            )

            basis_text = (
                point.asymptotic_basis
            )

            status_text = point.status

            flags: List[str] = []

            if point.near_critical:
                flags.append("NEAR")

            if point.projection_ill_conditioned:
                flags.append("ILL_CONDITIONED")

            if point.reflection_ratio_near_unity:
                flags.append("RATIO~1")

            if point.asymptotic_basis == "affine":
                flags.append("AFFINE")

            if flags:
                status_text += " [" + ",".join(flags) + "]"

            print(
                f"{index + 1:4d} | "
                f"{point.omega:+.10f} | "
                f"{point.k_minus:+.8e} | "
                f"{ratio_text} | "
                f"{zeros_text} | "
                f"{max_q_text} | "
                f"{basis_text:10s} | "
                f"{status_text}"
            )

            if point.status == "failed":
                print(
                    f"      ÉCHEC : {point.error_message}"
                )

    if verbose:
        _print_summary(
            results,
            omega_crit,
        )

    return results


# ============================================================================
# INTERVALLES SPECTRAUX SANS ZÉRO DÉTECTÉ
# ============================================================================

def _zero_count_intervals(
    results: Sequence[ResonancePoint],
) -> List[Tuple[float, float, int]]:
    """
    Identifie les groupes contigus de fréquences réussies pour
    lesquelles aucun changement de signe de Omega² n'est détecté.

    Retour :
        liste de tuples :
            (omega_min, omega_max, nombre_de_points)

    Les points ayant échoué interrompent un intervalle.
    """
    ordered = sorted(
        results,
        key=lambda point: point.omega,
    )

    intervals: List[Tuple[float, float, int]] = []

    current: List[float] = []

    def close_current() -> None:
        if not current:
            return

        intervals.append(
            (
                float(current[0]),
                float(current[-1]),
                len(current),
            )
        )

        current.clear()

    for point in ordered:
        valid_zero_count = (
            point.status == "success"
            and point.n_zeros_omega_sq == 0
        )

        if valid_zero_count:
            current.append(
                float(point.omega)
            )
        else:
            close_current()

    close_current()

    return intervals


# ============================================================================
# SYNTHÈSE
# ============================================================================

def _print_summary(
    results: Sequence[ResonancePoint],
    omega_crit: float,
) -> None:
    """Affiche un résumé du scan sans confondre échec et absence de zéro."""

    if not results:
        print("Aucun résultat.")
        return

    ordered = sorted(
        results,
        key=lambda point: point.omega,
    )

    successful = [
        point
        for point in ordered
        if point.status == "success"
    ]

    failed = [
        point
        for point in ordered
        if point.status != "success"
    ]

    print()
    print("=" * 118)
    print("SYNTHÈSE DU SCAN")
    print("=" * 118)

    print(
        f"Fréquences demandées          : {len(ordered)}"
    )

    print(
        f"Calculs réussis               : {len(successful)}"
    )

    print(
        f"Calculs échoués               : {len(failed)}"
    )

    if not successful:
        print(
            "Aucun calcul réussi : aucune conclusion spectrale "
            "ne peut être tirée."
        )
        print("=" * 118)
        return

    # --------------------------------------------------------------
    # Point le plus proche de k_minus = 0.
    # --------------------------------------------------------------

    p_crit = min(
        successful,
        key=lambda point: abs(point.k_minus),
    )

    print()
    print("Point réussi le plus proche de k_minus = 0 :")

    print(
        f"    omega                      : "
        f"{p_crit.omega:.12f}"
    )

    print(
        f"    omega - omega_crit         : "
        f"{p_crit.omega - omega_crit:+.6e}"
    )

    print(
        f"    k_minus                    : "
        f"{p_crit.k_minus:+.6e}"
    )

    print(
        f"    base asymptotique          : "
        f"{p_crit.asymptotic_basis}"
    )

    if np.isfinite(p_crit.reflection_ratio):
        print(
            f"    |A_out/A_in|               : "
            f"{p_crit.reflection_ratio:.8g}"
        )
    else:
        print(
            "    |A_out/A_in|               : N/A"
        )

    print(
        f"    changements de signe       : "
        f"{p_crit.n_zeros_omega_sq}"
    )

    print(
        f"    max|Q/m²|                  : "
        f"{p_crit.max_abs_Q_over_m2:.8e}"
    )

    # --------------------------------------------------------------
    # Statistiques de projection.
    # --------------------------------------------------------------

    near_count = sum(
        point.near_critical
        for point in successful
    )

    ill_conditioned_count = sum(
        point.projection_ill_conditioned
        for point in successful
    )

    affine_count = sum(
        point.asymptotic_basis == "affine"
        for point in successful
    )

    ratio_near_unity_count = sum(
        point.reflection_ratio_near_unity
        for point in successful
    )

    finite_ratios = np.asarray(
        [
            point.reflection_ratio
            for point in successful
            if np.isfinite(point.reflection_ratio)
        ],
        dtype=np.float64,
    )

    print()
    print("Diagnostics de projection :")

    print(
        f"    points near_critical       : "
        f"{near_count}"
    )

    print(
        f"    projections mal conditionnées : "
        f"{ill_conditioned_count}"
    )

    print(
        f"    points en base affine      : "
        f"{affine_count}"
    )

    print(
        f"    rapports proches de 1      : "
        f"{ratio_near_unity_count}"
    )

    if finite_ratios.size:
        print(
            f"    rapport minimal            : "
            f"{np.min(finite_ratios):.8g}"
        )

        print(
            f"    rapport maximal            : "
            f"{np.max(finite_ratios):.8g}"
        )

        print(
            f"    rapports finis             : "
            f"{len(finite_ratios)}"
        )
    else:
        print(
            "    aucun rapport d'amplitude fini."
        )

    # --------------------------------------------------------------
    # Changements de signe.
    # --------------------------------------------------------------

    zeros = np.asarray(
        [
            point.n_zeros_omega_sq
            for point in successful
        ],
        dtype=np.int64,
    )

    print()
    print("Changements de signe de Omega² :")

    print(
        f"    minimum                    : "
        f"{int(np.min(zeros))}"
    )

    print(
        f"    maximum                    : "
        f"{int(np.max(zeros))}"
    )

    print(
        f"    médiane                    : "
        f"{float(np.median(zeros)):.4g}"
    )

    # --------------------------------------------------------------
    # Intervalles contigus sans changement de signe détecté.
    # --------------------------------------------------------------

    intervals = _zero_count_intervals(
        ordered
    )

    print()
    print(
        "Intervalles échantillonnés avec n_zeros = 0 :"
    )

    if intervals:
        for interval_index, (
            omega_min,
            omega_max,
            n_points,
        ) in enumerate(intervals, start=1):

            width = omega_max - omega_min

            print(
                f"    intervalle {interval_index} : "
                f"[{omega_min:.10f}, {omega_max:.10f}]"
            )

            print(
                f"        largeur brute           : "
                f"{width:.8e}"
            )

            print(
                f"        points consécutifs      : "
                f"{n_points}"
            )

        if len(intervals) == 1:
            print(
                "    Une seule composante échantillonnée a été détectée."
            )
        else:
            print(
                "    Plusieurs composantes disjointes ont été détectées. "
                "Leur enveloppe totale ne doit pas être interprétée "
                "comme une seule fenêtre."
            )

    else:
        print(
            "    aucun intervalle contigu sans changement de signe "
            "détecté."
        )

    # --------------------------------------------------------------
    # Limites d'interprétation.
    # --------------------------------------------------------------

    if failed:
        print()
        print(
            "ATTENTION : des fréquences ont échoué. "
            "Les intervalles spectraux sont donc incomplets."
        )

    print()
    print(
        "Interprétation : l'absence de changement de signe dans "
        "les profils échantillonnés ne démontre pas l'absence "
        "de racines entre les points ni une transparence physique."
    )

    print(
        "La proximité de k_minus = 0, le mauvais conditionnement "
        "de la projection plane et un rapport proche de l'unité "
        "sont trois diagnostics distincts."
    )

    print("=" * 118)
    print()


# ============================================================================
# EXPORT CSV
# ============================================================================

def save_results_csv(
    results: Sequence[ResonancePoint],
    path: str | Path,
) -> None:
    """
    Écrit les résultats dans un CSV.

    Les fréquences ayant échoué sont conservées.

    L'écriture est atomique :
    - création d'un fichier temporaire dans le répertoire cible ;
    - écriture complète ;
    - flush et fsync ;
    - remplacement de la destination.

    Le répertoire parent est créé s'il n'existe pas.
    """
    path = Path(path)

    if not results:
        raise ValueError(
            "Aucun résultat à sauvegarder."
        )

    if path.name == "":
        raise ValueError(
            "Le chemin doit désigner un fichier."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        field.name
        for field in fields(ResonancePoint)
    ]

    fd = None
    temporary_path = None

    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
            text=True,
        )

        temporary_path = Path(
            temporary_name
        )

        with os.fdopen(
            fd,
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            fd = None

            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
                extrasaction="raise",
            )

            writer.writeheader()

            for point in results:
                writer.writerow(
                    asdict(point)
                )

            handle.flush()
            os.fsync(
                handle.fileno()
            )

        os.replace(
            temporary_path,
            path,
        )

    except Exception:
        if fd is not None:
            os.close(fd)

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

        raise

    print(
        f"Résultats sauvegardés : {path.resolve()}"
    )


# ============================================================================
# EXPORT JSON MÉTADONNÉES
# ============================================================================

def save_scan_metadata(
    results: Sequence[ResonancePoint],
    path: str | Path,
    *,
    spin: float,
    l: int,
    m: int,
    n_freqs: int,
    span: float,
    adaptive: bool,
    densify_factor: float,
    r_star_min: float,
    r_star_max: float,
    num_points: int,
    theta: float,
) -> None:
    """
    Sauvegarde les paramètres du scan et les statistiques globales.

    Le CSV conserve les données point par point.
    Ce JSON conserve les paramètres permettant de reconstruire
    le protocole.
    """
    if not results:
        raise ValueError(
            "Impossible de sauvegarder les métadonnées d'un scan vide."
        )

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    successful = [
        point
        for point in results
        if point.status == "success"
    ]

    failed = [
        point
        for point in results
        if point.status != "success"
    ]

    payload = {
        "module": "test_resonance",
        "module_version": MODULE_VERSION,

        "parameters": {
            "spin": float(spin),
            "l": int(l),
            "m": int(m),
            "n_freqs": int(n_freqs),
            "span": float(span),
            "adaptive": bool(adaptive),
            "densify_factor": float(densify_factor),
            "r_star_min": float(r_star_min),
            "r_star_max": float(r_star_max),
            "num_points": int(num_points),
            "theta": float(theta),
        },

        "thresholds": {
            "k_minus_singular": float(
                K_MINUS_SINGULAR
            ),
            "k_minus_affine_threshold": float(
                K_MINUS_AFFINE_THRESHOLD
            ),
            "ratio_near_unity": float(
                RATIO_NEAR_ONE
            ),
            "zero_atol": float(
                ZERO_ATOL
            ),
        },

        "summary": {
            "number_of_frequencies": len(results),
            "successful": len(successful),
            "failed": len(failed),
            "affine_basis_count": sum(
                point.asymptotic_basis == "affine"
                for point in successful
            ),
            "near_critical_count": sum(
                point.near_critical
                for point in successful
            ),
            "projection_ill_conditioned_count": sum(
                point.projection_ill_conditioned
                for point in successful
            ),
            "reflection_ratio_near_unity_count": sum(
                point.reflection_ratio_near_unity
                for point in successful
            ),
        },

        "interpretation_limits": [
            "The sampled zero count is not an exact root count.",
            "A zero-count interval is a sampled spectral interval.",
            "The reflection ratio is an amplitude ratio, not a flux ratio.",
            "Affine coefficients are not independent scattering amplitudes.",
            "Numerical diagnostics do not establish physical transparency.",
        ],
    }

    fd = None
    temporary_path = None

    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
            text=True,
        )

        temporary_path = Path(
            temporary_name
        )

        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as handle:
            fd = None

            json.dump(
                payload,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            handle.write("\n")
            handle.flush()
            os.fsync(
                handle.fileno()
            )

        os.replace(
            temporary_path,
            path,
        )

    except Exception:
        if fd is not None:
            os.close(fd)

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

        raise

    print(
        f"Métadonnées sauvegardées : {path.resolve()}"
    )


# ============================================================================
# ARGUMENTS CLI
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan spectral autour de omega = m*Omega_H_minus "
            "et diagnostic du régime k_minus -> 0."
        )
    )

    parser.add_argument(
        "--spin",
        type=float,
        default=0.9,
        help="Paramètre de spin a/M, avec 0 < spin < 1.",
    )

    parser.add_argument(
        "--l",
        type=int,
        default=1,
        help="Nombre quantique multipolaire l.",
    )

    parser.add_argument(
        "--m",
        type=int,
        default=1,
        help="Nombre quantique azimutal m.",
    )

    parser.add_argument(
        "--n-freqs",
        type=int,
        default=41,
        help="Nombre de fréquences du scan (minimum 3).",
    )

    parser.add_argument(
        "--span",
        type=float,
        default=0.05,
        help="Demi-largeur de la fenêtre spectrale.",
    )

    parser.add_argument(
        "--r-star-min",
        type=float,
        default=-25.0,
        help="Borne inférieure de la grille tortue.",
    )

    parser.add_argument(
        "--r-star-max",
        type=float,
        default=30.0,
        help="Borne supérieure de la grille tortue.",
    )

    parser.add_argument(
        "--num-points",
        type=int,
        default=4000,
        help="Nombre de points de la grille radiale.",
    )

    parser.add_argument(
        "--theta",
        type=float,
        default=np.pi / 4.0,
        help="Angle polaire en radians.",
    )

    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Désactiver le maillage spectral adaptatif.",
    )

    parser.add_argument(
        "--densify",
        type=float,
        default=2.5,
        help="Facteur de densification du maillage spectral.",
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Chemin du CSV de sortie.",
    )

    parser.add_argument(
        "--metadata-json",
        type=str,
        default=None,
        help="Chemin du JSON de métadonnées.",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Désactiver l'affichage détaillé.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {MODULE_VERSION}",
    )

    return parser.parse_args()


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

def main() -> int:
    args = parse_args()

    adaptive = not args.no_adaptive
    verbose = not args.quiet

    try:
        results = scan_superradiant_window(
            spin=args.spin,
            l=args.l,
            m=args.m,
            n_freqs=args.n_freqs,
            span=args.span,
            r_star_min=args.r_star_min,
            r_star_max=args.r_star_max,
            num_points=args.num_points,
            theta=args.theta,
            adaptive=adaptive,
            densify_factor=args.densify,
            verbose=verbose,
        )

        if args.csv:
            save_results_csv(
                results,
                args.csv,
            )

        if args.metadata_json:
            save_scan_metadata(
                results,
                args.metadata_json,
                spin=args.spin,
                l=args.l,
                m=args.m,
                n_freqs=args.n_freqs,
                span=args.span,
                adaptive=adaptive,
                densify_factor=args.densify,
                r_star_min=args.r_star_min,
                r_star_max=args.r_star_max,
                num_points=args.num_points,
                theta=args.theta,
            )

        failed_count = sum(
            point.status != "success"
            for point in results
        )

        if failed_count:
            print(
                f"ATTENTION : {failed_count} fréquence(s) "
                "n'ont pas pu être calculées.",
                file=sys.stderr,
            )
            return 2

        return 0

    except (
        TypeError,
        ValueError,
        ArithmeticError,
        FloatingPointError,
        RuntimeError,
        OSError,
    ) as exc:
        print(
            f"ERREUR : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
