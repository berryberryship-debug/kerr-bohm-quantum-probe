
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convergence.py
==============

Outils d'analyse de convergence à trois résolutions et extrapolation
de Richardson.

Auteur : Xioranne Lessard
Projet : Axioms Base Labs

OBJECTIF
--------

Évaluer la convergence d'une grandeur numérique calculée à trois
résolutions successives :

    N, r*N, r²*N

où :
    N  : résolution la plus grossière ;
    r  : facteur de raffinement strictement supérieur à 1 ;
    r²N: résolution la plus fine.

L'ordre observé est estimé par :

    p = ln(|Q_N - Q_rN| / |Q_rN - Q_r²N|) / ln(r)

Sous l'hypothèse d'une erreur dominante en loi de puissance :

    Q(h) = Q_exact + C*h^p + termes d'ordre supérieur

l'extrapolation de Richardson est :

    Q_R = Q_fine + (Q_fine - Q_medium)/(r^p - 1)

L'erreur estimée sur la grille fine est :

    E_fine = |Q_R - Q_fine|

LIMITES MÉTHODOLOGIQUES
----------------------

L'ordre observé ne constitue pas une preuve de convergence asymptotique.

L'extrapolation de Richardson est conditionnelle à plusieurs hypothèses :

1. les trois résolutions sont correctement ordonnées ;
2. le même problème numérique est résolu aux trois résolutions ;
3. les erreurs appartiennent à un régime asymptotique comparable ;
4. la convergence est suffisamment monotone ;
5. le comportement dominant peut être représenté par une puissance
   de la taille de maille.

Une convergence oscillatoire, une saturation numérique ou un changement
de régime peuvent rendre l'extrapolation non pertinente.

Le module ne vérifie pas lui-même que les résolutions correspondent
à des maillages physiquement comparables. Cette responsabilité appartient
au protocole expérimental appelant ce module.

COMPATIBILITÉ
-------------

L'interface publique conserve les paramètres :

    convergence_study(
        values,
        refinement_ratio=2.0,
        tolerance=1e-3
    )

Les clés de résultat historiques sont conservées. Des champs de
diagnostic supplémentaires sont ajoutés sans supprimer les anciens.

Les statuts historiques utilisés dans les tests sont conservés :

    not_assessable
    not_assessable_non_finite_value
    saturated_or_stable
    saturated_or_not_assessable
    oscillatory_non_monotonic
    not_convergent_or_non_asymptotic
    richardson_not_assessable
    relative_error_not_defined
    converged_within_requested_tolerance
    converging_but_tolerance_not_reached
"""

from __future__ import annotations

import math
import sys

from collections.abc import Sequence
from typing import Any, Dict, List, Optional


# =====================================================================
# Constantes numériques
# =====================================================================

FLOAT_EPSILON = sys.float_info.epsilon

# Facteur de sécurité utilisé pour distinguer une différence nulle
# à la précision flottante d'une différence effectivement mesurable.
#
# Ce seuil est relatif à l'échelle des valeurs comparées.
# Il ne constitue pas une tolérance physique.
DEFAULT_ROUNDOFF_FACTOR = 32.0

# Valeur minimale admise pour le dénominateur de Richardson après
# transformation numérique stable.
DEFAULT_DENOMINATOR_FACTOR = 32.0


# =====================================================================
# Validation élémentaire
# =====================================================================

def _finite_number(value: Any) -> bool:
    """
    Indique si une valeur peut être interprétée comme un nombre fini.

    Les booléens sont explicitement exclus : en Python, bool est une
    sous-classe de int, mais True et False ne sont pas des mesures
    numériques acceptables dans ce contexte.

    Les chaînes numériques sont acceptées pour conserver une certaine
    tolérance d'entrée. Les chaînes non numériques sont rejetées.
    """
    if isinstance(value, bool):
        return False

    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _as_finite_float(value: Any, name: str) -> float:
    """
    Convertit une valeur en float après validation.

    Lève ValueError si la valeur n'est pas un nombre fini.
    """
    if not _finite_number(value):
        raise ValueError(
            f"{name} doit être un nombre réel fini ; valeur reçue : "
            f"{value!r}"
        )

    return float(value)


def _validate_positive_parameter(
    value: Any,
    name: str,
    *,
    strictly_greater_than_one: bool = False,
) -> float:
    """
    Valide un paramètre strictement positif.

    Si strictly_greater_than_one=True, la valeur doit être > 1.
    """
    result = _as_finite_float(value, name)

    if strictly_greater_than_one:
        if result <= 1.0:
            raise ValueError(
                f"{name} doit être strictement supérieur à 1."
            )
    elif result <= 0.0:
        raise ValueError(
            f"{name} doit être strictement positif."
        )

    return result


def _normalise_values(values: Sequence[Any]) -> List[Any]:
    """
    Matérialise les valeurs sans modifier la séquence d'origine.

    Une chaîne ou un objet non séquentiel n'est pas considéré comme
    une collection de mesures.

    Une séquence peut contenir des valeurs non finies : elles sont
    traitées par convergence_study et produisent un statut explicite.
    """
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(
            "values doit être une séquence de mesures numériques, "
            "pas une chaîne."
        )

    try:
        selected = list(values)
    except TypeError as exc:
        raise ValueError(
            "values doit être une séquence ou un itérable de mesures."
        ) from exc

    if len(selected) < 3:
        raise ValueError(
            "Trois résolutions au minimum sont requises."
        )

    return selected


# =====================================================================
# Outils numériques internes
# =====================================================================

def _difference_scale(
    q_coarse: float,
    q_medium: float,
    q_fine: float,
) -> float:
    """
    Détermine l'échelle des trois mesures.

    L'utilisation d'une échelle relative évite de traiter comme nulles
    des différences légitimes simplement parce que les valeurs sont
    exprimées dans une unité très petite.

    Si les trois valeurs sont nulles, l'échelle vaut zéro.
    """
    return max(
        abs(q_coarse),
        abs(q_medium),
        abs(q_fine),
    )


def _roundoff_threshold(scale: float) -> float:
    """
    Seuil relatif de résolution flottante pour les différences.

    Ce seuil sert uniquement à identifier une différence indiscernable
    de zéro à la précision machine, compte tenu de l'échelle des données.
    """
    if scale == 0.0:
        return 0.0

    return (
        DEFAULT_ROUNDOFF_FACTOR
        * FLOAT_EPSILON
        * scale
    )


def _same_sign_or_zero(
    first_difference: float,
    second_difference: float,
) -> bool:
    """
    Indique si les deux différences ont le même signe ou si l'une
    d'elles est nulle.

    Cette fonction évite le produit d1*d2, qui pourrait déborder
    pour des valeurs de grande amplitude.
    """
    if first_difference == 0.0 or second_difference == 0.0:
        return True

    return (
        (first_difference > 0.0 and second_difference > 0.0)
        or
        (first_difference < 0.0 and second_difference < 0.0)
    )


def _safe_observed_order(
    abs_d_coarse_medium: float,
    abs_d_medium_fine: float,
    refinement_ratio: float,
) -> Optional[float]:
    """
    Calcule l'ordre observé à partir des logarithmes.

    La forme logarithmique évite de calculer directement le quotient
    des différences, qui pourrait déborder ou sous-déborder.

    Retourne None si le calcul n'est pas représentable.
    """
    if (
        abs_d_coarse_medium <= 0.0
        or abs_d_medium_fine <= 0.0
    ):
        return None

    try:
        numerator = (
            math.log(abs_d_coarse_medium)
            - math.log(abs_d_medium_fine)
        )

        denominator = math.log(refinement_ratio)

        if denominator <= 0.0 or not math.isfinite(denominator):
            return None

        order = numerator / denominator

    except (ValueError, OverflowError, ZeroDivisionError):
        return None

    if not math.isfinite(order):
        return None

    return order


def _safe_richardson_denominator(
    order: float,
    refinement_ratio: float,
) -> Optional[float]:
    """
    Calcule r**p - 1 sous une forme numériquement plus stable.

    expm1(x) est préférable à exp(x)-1 lorsque x est proche de zéro.

    Retourne None si le dénominateur n'est pas représentable.
    """
    exponent = order * math.log(refinement_ratio)

    if not math.isfinite(exponent):
        return None

    try:
        denominator = math.expm1(exponent)
    except OverflowError:
        return None

    if not math.isfinite(denominator):
        return None

    threshold = (
        DEFAULT_DENOMINATOR_FACTOR
        * FLOAT_EPSILON
    )

    if abs(denominator) <= threshold:
        return None

    return denominator


def _safe_relative_error(
    absolute_error: float,
    extrapolated_value: float,
    threshold: float,
) -> Optional[float]:
    """
    Calcule l'erreur relative lorsque la valeur extrapolée est
    suffisamment éloignée de zéro.

    Retourne None si une erreur relative n'a pas de sens numérique
    stable à l'échelle choisie.
    """
    if abs(extrapolated_value) <= threshold:
        return None

    relative_error = (
        absolute_error / abs(extrapolated_value)
    )

    if not math.isfinite(relative_error):
        return None

    return relative_error


# =====================================================================
# Construction du résultat
# =====================================================================

def _base_result(
    selected: List[Any],
    ratio: float,
    tolerance: float,
) -> Dict[str, Any]:
    """
    Initialise un dictionnaire de résultat complet.

    Les champs historiques sont conservés. Les champs supplémentaires
    décrivent les hypothèses, les diagnostics et les limites numériques.
    """
    return {
        # -------------------------------------------------------------
        # Champs historiques
        # -------------------------------------------------------------
        "values": list(selected),
        "refinement_ratio": ratio,
        "abs_diff_coarse_medium": None,
        "abs_diff_medium_fine": None,
        "observed_order": None,
        "richardson_extrapolated_value": None,
        "fine_grid_error_estimate": None,
        "fine_grid_relative_error_estimate": None,
        "convergence_status": "not_assessable",

        # -------------------------------------------------------------
        # Diagnostics complémentaires
        # -------------------------------------------------------------
        "number_of_values_received": len(selected),
        "number_of_values_used": 3,
        "selected_values_are_finite": False,
        "selected_values_are_monotonic": None,
        "monotonic_direction": None,
        "difference_scale": None,
        "roundoff_threshold": None,
        "observed_order_method": "logarithmic_difference_ratio",
        "richardson_method": "three_resolution_power_law",
        "richardson_denominator": None,
        "absolute_error_is_finite": None,
        "relative_error_is_defined": None,
        "requested_tolerance": tolerance,

        # -------------------------------------------------------------
        # Contrat méthodologique
        # -------------------------------------------------------------
        "assumptions": [
            "Les valeurs sont ordonnées de la résolution la plus "
            "grossière à la résolution la plus fine.",
            "Les trois calculs représentent le même problème numérique.",
            "L'ordre observé suppose un régime asymptotique comparable.",
            "L'extrapolation de Richardson suppose une erreur dominante "
            "en loi de puissance.",
            "Une convergence monotone est requise pour l'extrapolation "
            "dans cette implémentation.",
        ],

        "limitations": [
            "L'ordre observé ne prouve pas à lui seul la convergence.",
            "Le module ne vérifie pas l'équivalence physique des maillages.",
            "Le module ne contrôle pas la cohérence des conditions aux limites.",
            "Le module ne détecte pas un changement de modèle entre résolutions.",
        ],
    }


# =====================================================================
# Étude de convergence principale
# =====================================================================

def convergence_study(
    values: Sequence[Any],
    refinement_ratio: float = 2.0,
    tolerance: float = 1e-3,
) -> Dict[str, Any]:
    """
    Étudie la convergence à partir des trois dernières résolutions.

    Paramètres
    ----------
    values:
        Séquence ordonnée de la résolution la plus grossière à la plus
        fine. Si plus de trois valeurs sont fournies, seules les trois
        dernières sont utilisées.

    refinement_ratio:
        Rapport constant entre deux résolutions successives.
        Doit être fini et strictement supérieur à 1.

    tolerance:
        Tolérance relative demandée pour l'erreur estimée sur la grille
        fine. Doit être finie et strictement positive.

    Retour
    ------
    dict
        Dictionnaire contenant les mesures, l'ordre observé,
        l'extrapolation de Richardson, les estimations d'erreur,
        un statut de convergence et des diagnostics complémentaires.

    Statuts
    -------
    saturated_or_stable:
        Les trois valeurs sont identiques à la précision flottante
        considérée.

    saturated_or_not_assessable:
        Une seule des deux différences successives est indiscernable
        de zéro.

    oscillatory_non_monotonic:
        Les deux différences successives ont des signes opposés.

    not_convergent_or_non_asymptotic:
        L'ordre observé est nul, négatif ou non exploitable.

    richardson_not_assessable:
        L'ordre est calculable, mais le dénominateur de Richardson
        n'est pas numériquement exploitable.

    relative_error_not_defined:
        Une extrapolation est calculable, mais sa valeur est trop proche
        de zéro pour définir une erreur relative stable.

    converged_within_requested_tolerance:
        L'erreur relative estimée est strictement inférieure à tolerance.

    converging_but_tolerance_not_reached:
        L'erreur relative estimée est supérieure ou égale à tolerance.
    """

    # -----------------------------------------------------------------
    # 1. Validation des paramètres
    # -----------------------------------------------------------------

    selected_all = _normalise_values(values)

    ratio = _validate_positive_parameter(
        refinement_ratio,
        "refinement_ratio",
        strictly_greater_than_one=True,
    )

    tol = _validate_positive_parameter(
        tolerance,
        "tolerance",
    )

    # Les trois dernières valeurs sont retenues, conformément au
    # contrat historique du module.
    selected = selected_all[-3:]

    result = _base_result(
        selected=selected,
        ratio=ratio,
        tolerance=tol,
    )

    # -----------------------------------------------------------------
    # 2. Contrôle des valeurs finies
    # -----------------------------------------------------------------

    if not all(_finite_number(value) for value in selected):
        result["convergence_status"] = (
            "not_assessable_non_finite_value"
        )

        result["selected_values_are_finite"] = False

        return result

    q_coarse, q_medium, q_fine = (
        float(value) for value in selected
    )

    result["selected_values_are_finite"] = True
    result["values"] = [
        q_coarse,
        q_medium,
        q_fine,
    ]

    # -----------------------------------------------------------------
    # 3. Différences successives
    # -----------------------------------------------------------------

    d_coarse_medium = q_medium - q_coarse
    d_medium_fine = q_fine - q_medium

    abs_d_coarse_medium = abs(d_coarse_medium)
    abs_d_medium_fine = abs(d_medium_fine)

    result["abs_diff_coarse_medium"] = (
        abs_d_coarse_medium
    )

    result["abs_diff_medium_fine"] = (
        abs_d_medium_fine
    )

    scale = _difference_scale(
        q_coarse,
        q_medium,
        q_fine,
    )

    threshold = _roundoff_threshold(scale)

    result["difference_scale"] = scale
    result["roundoff_threshold"] = threshold

    # -----------------------------------------------------------------
    # 4. Direction de variation
    # -----------------------------------------------------------------

    if (
        d_coarse_medium > 0.0
        and d_medium_fine > 0.0
    ):
        result["monotonic_direction"] = "increasing"
        result["selected_values_are_monotonic"] = True

    elif (
        d_coarse_medium < 0.0
        and d_medium_fine < 0.0
    ):
        result["monotonic_direction"] = "decreasing"
        result["selected_values_are_monotonic"] = True

    elif d_coarse_medium == 0.0 and d_medium_fine == 0.0:
        result["monotonic_direction"] = "constant"
        result["selected_values_are_monotonic"] = True

    elif d_coarse_medium == 0.0:
        result["monotonic_direction"] = "undetermined_first_difference"
        result["selected_values_are_monotonic"] = None

    elif d_medium_fine == 0.0:
        result["monotonic_direction"] = "undetermined_second_difference"
        result["selected_values_are_monotonic"] = None

    else:
        result["monotonic_direction"] = "oscillatory"
        result["selected_values_are_monotonic"] = False

    # -----------------------------------------------------------------
    # 5. Détection d'une saturation numérique
    # -----------------------------------------------------------------

    first_is_zero = (
        abs_d_coarse_medium <= threshold
    )

    second_is_zero = (
        abs_d_medium_fine <= threshold
    )

    if first_is_zero and second_is_zero:
        result.update({
            "richardson_extrapolated_value": q_fine,
            "fine_grid_error_estimate": 0.0,
            "fine_grid_relative_error_estimate": 0.0,
            "absolute_error_is_finite": True,
            "relative_error_is_defined": True,
            "convergence_status": "saturated_or_stable",
        })

        return result

    if first_is_zero or second_is_zero:
        result["convergence_status"] = (
            "saturated_or_not_assessable"
        )

        return result

    # -----------------------------------------------------------------
    # 6. Détection de la convergence oscillatoire
    # -----------------------------------------------------------------

    if not _same_sign_or_zero(
        d_coarse_medium,
        d_medium_fine,
    ):
        result["convergence_status"] = (
            "oscillatory_non_monotonic"
        )

        return result

    # -----------------------------------------------------------------
    # 7. Ordre de convergence observé
    # -----------------------------------------------------------------

    order = _safe_observed_order(
        abs_d_coarse_medium,
        abs_d_medium_fine,
        ratio,
    )

    if order is None:
        result["convergence_status"] = (
            "not_convergent_or_non_asymptotic"
        )

        return result

    result["observed_order"] = order

    if order <= 0.0:
        result["convergence_status"] = (
            "not_convergent_or_non_asymptotic"
        )

        return result

    # -----------------------------------------------------------------
    # 8. Dénominateur de Richardson
    # -----------------------------------------------------------------

    denominator = _safe_richardson_denominator(
        order,
        ratio,
    )

    if denominator is None:
        result["convergence_status"] = (
            "richardson_not_assessable"
        )

        return result

    result["richardson_denominator"] = denominator

    # -----------------------------------------------------------------
    # 9. Extrapolation
    # -----------------------------------------------------------------

    correction = d_medium_fine / denominator

    extrapolated = q_fine + correction

    if not math.isfinite(extrapolated):
        result["convergence_status"] = (
            "richardson_not_assessable"
        )

        return result

    fine_error = abs(correction)

    if not math.isfinite(fine_error):
        result["convergence_status"] = (
            "richardson_not_assessable"
        )

        return result

    result["richardson_extrapolated_value"] = extrapolated
    result["fine_grid_error_estimate"] = fine_error
    result["absolute_error_is_finite"] = True

    # -----------------------------------------------------------------
    # 10. Erreur relative
    # -----------------------------------------------------------------

    relative_error = _safe_relative_error(
        fine_error,
        extrapolated,
        threshold,
    )

    if relative_error is None:
        result["fine_grid_relative_error_estimate"] = None
        result["relative_error_is_defined"] = False
        result["convergence_status"] = (
            "relative_error_not_defined"
        )

        return result

    result["fine_grid_relative_error_estimate"] = (
        relative_error
    )

    result["relative_error_is_defined"] = True

    # -----------------------------------------------------------------
    # 11. Décision par rapport à la tolérance
    # -----------------------------------------------------------------

    if relative_error < tol:
        result["convergence_status"] = (
            "converged_within_requested_tolerance"
        )

    else:
        result["convergence_status"] = (
            "converging_but_tolerance_not_reached"
        )

    return result


# =====================================================================
# Interface de diagnostic lisible
# =====================================================================

def format_convergence_report(
    result: Dict[str, Any],
    *,
    title: str = "RAPPORT DE CONVERGENCE",
) -> str:
    """
    Formate un résultat convergence_study sous forme de rapport texte.

    Cette fonction ne recalcule aucune grandeur. Elle présente les
    champs déjà produits par convergence_study.

    Elle peut être utilisée dans les rapports d'expérience, les journaux
    d'audit ou les exports de résultats.
    """
    if not isinstance(result, dict):
        raise TypeError("result doit être un dictionnaire.")

    lines = [
        "=" * 72,
        title,
        "=" * 72,
        "",
        f"Statut                 : {result.get('convergence_status')}",
        f"Valeurs utilisées      : {result.get('values')}",
        f"Facteur de raffinement : {result.get('refinement_ratio')}",
        f"Tolérance demandée     : {result.get('requested_tolerance')}",
        "",
        "DIFFÉRENCES",
        "-" * 72,
        (
            "Grossière -> moyenne : "
            f"{result.get('abs_diff_coarse_medium')}"
        ),
        (
            "Moyenne -> fine      : "
            f"{result.get('abs_diff_medium_fine')}"
        ),
        (
            "Échelle des données  : "
            f"{result.get('difference_scale')}"
        ),
        (
            "Seuil d'arrondi      : "
            f"{result.get('roundoff_threshold')}"
        ),
        "",
        "EXTRAPOLATION",
        "-" * 72,
        f"Ordre observé         : {result.get('observed_order')}",
        (
            "Valeur extrapolée    : "
            f"{result.get('richardson_extrapolated_value')}"
        ),
        (
            "Erreur absolue fine  : "
            f"{result.get('fine_grid_error_estimate')}"
        ),
        (
            "Erreur relative fine : "
            f"{result.get('fine_grid_relative_error_estimate')}"
        ),
        "",
        "DIAGNOSTICS",
        "-" * 72,
        (
            "Valeurs finies       : "
            f"{result.get('selected_values_are_finite')}"
        ),
        (
            "Variation monotone   : "
            f"{result.get('selected_values_are_monotonic')}"
        ),
        (
            "Direction            : "
            f"{result.get('monotonic_direction')}"
        ),
        (
            "Dénominateur         : "
            f"{result.get('richardson_denominator')}"
        ),
        "",
        "HYPOTHÈSES",
        "-" * 72,
    ]

    for assumption in result.get("assumptions", []):
        lines.append(f"- {assumption}")

    lines.extend([
        "",
        "LIMITES",
        "-" * 72,
    ])

    for limitation in result.get("limitations", []):
        lines.append(f"- {limitation}")

    lines.append("=" * 72)

    return "\n".join(lines)


# =====================================================================
# Auto-vérifications élémentaires
# =====================================================================

def _self_check() -> None:
    """
    Vérifications autonomes minimales.

    Ces contrôles ne remplacent pas test_integration.py.
    Ils permettent de vérifier rapidement les cas fondamentaux
    lorsque le module est exécuté directement.
    """
    cases = [
        (
            [1.0, 1.25, 1.375],
            1.0,
            1.5,
            "converging_but_tolerance_not_reached",
        ),
        (
            [0.04, 0.01, 0.0025],
            2.0,
            0.0,
            "relative_error_not_defined",
        ),
        (
            [
                1.0001,
                1.00001,
                1.000001,
            ],
            3.321928094887362,
            1.0,
            "converged_within_requested_tolerance",
        ),
    ]

    for values, expected_order, expected_limit, expected_status in cases:
        result = convergence_study(values)

        if result["observed_order"] is None:
            raise AssertionError(
                f"Ordre non calculé pour {values!r}"
            )

        if not math.isclose(
            result["observed_order"],
            expected_order,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise AssertionError(
                f"Ordre incorrect pour {values!r}: "
                f"{result['observed_order']}"
            )

        if not math.isclose(
            result["richardson_extrapolated_value"],
            expected_limit,
            rel_tol=1e-8,
            abs_tol=1e-8,
        ):
            raise AssertionError(
                f"Extrapolation incorrecte pour {values!r}: "
                f"{result['richardson_extrapolated_value']}"
            )

        if result["convergence_status"] != expected_status:
            raise AssertionError(
                f"Statut incorrect pour {values!r}: "
                f"{result['convergence_status']}"
            )

    # Convergence oscillatoire.
    oscillatory = convergence_study([0.0, 1.0, 0.0])

    if oscillatory["convergence_status"] != (
        "oscillatory_non_monotonic"
    ):
        raise AssertionError(
            "Le cas oscillatoire n'a pas été détecté."
        )

    # Saturation stable.
    stable = convergence_study([2.0, 2.0, 2.0])

    if stable["convergence_status"] != "saturated_or_stable":
        raise AssertionError(
            "Le cas de saturation stable n'a pas été détecté."
        )

    # Valeurs non finies.
    non_finite = convergence_study(
        [1.0, float("nan"), 2.0]
    )

    if non_finite["convergence_status"] != (
        "not_assessable_non_finite_value"
    ):
        raise AssertionError(
            "Le cas non fini n'a pas été détecté."
        )


# =====================================================================
# Exécution directe
# =====================================================================

if __name__ == "__main__":
    _self_check()

    print(
        "convergence.py : auto-vérifications élémentaires réussies."
    )

    example = convergence_study(
        [1.0, 1.25, 1.375],
        refinement_ratio=2.0,
        tolerance=1e-3,
    )

    print()
    print(format_convergence_report(example))
