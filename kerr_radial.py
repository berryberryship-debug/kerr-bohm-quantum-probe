
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
kerr_radial.py
==============

Version : 2.0.1

Paramètres analytiques de Kerr, coordonnée tortue inter-horizons,
inversion numérique contrôlée, constante de séparation de Carter
et potentiel effectif de l'équation radiale.

Domaine géométrique des paramètres :
    M > 0
    0 <= a < M

Domaine de la coordonnée tortue inter-horizons :
    M > 0
    0 < a < M
    r_- < r < r_+

Le cas a = 0 est conservé dans KerrParameters pour les propriétés
géométriques générales, mais il ne possède pas deux horizons
distincts permettant d'utiliser la coordonnée tortue inter-horizons
définie ici.

Convention de coordonnée tortue :
    r* -> -infini lorsque r -> r_+
    r* -> +infini lorsque r -> r_-

Gravité de surface :
    kappa_plus  : magnitude positive à l'horizon externe
    kappa_minus : magnitude positive à l'horizon interne
    kappa_minus_signed : convention signée négative

Convention du spin :
    chi = a/M

Constante de séparation :
    La fonction carter_separation_constant conserve le développement
    perturbatif d'ordre c² du fichier initial.

    Elle ne constitue pas un solveur exact de l'équation angulaire
    sphéroïdale.

Potentiel :
    La fonction effective_schrodinger_potential conserve la formule
    du modèle initial. Sa validation physique exige une comparaison
    indépendante avec l'équation radiale exacte et la transformation
    utilisée dans integrate_modes.py.

Limites numériques :
    - Les calculs sont réalisés en précision flottante usuelle.
    - La coordonnée r peut s'arrondir sur un horizon lorsque la
      distance correspondante devient inférieure à la résolution
      représentable en float64.
    - Les distances aux horizons sont également retournées sous
      forme logarithmique.
    - Un résidu faible ne constitue pas une validation physique.
    - La convergence de l'inversion ne constitue pas une étude de
      convergence de l'intégration radiale.

Dépendances :
    numpy
    scipy

Ce module fournit des fonctions géométriques et numériques.
Il ne démontre pas à lui seul la validité du modèle radial.
"""

from __future__ import annotations

import math
import sys

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from scipy.optimize import brentq


# ============================================================================
# CONSTANTES NUMÉRIQUES
# ============================================================================

MODULE_VERSION = "2.0.1"

_FLOAT_EPS = float(np.finfo(float).eps)
_FLOAT_TINY = float(np.finfo(float).tiny)
_FLOAT_SUBNORMAL = float(np.nextafter(0.0, 1.0))

_LOG_FLOAT_TINY = math.log(_FLOAT_TINY)
_LOG_FLOAT_SUBNORMAL = math.log(_FLOAT_SUBNORMAL)
_LOG_FLOAT_MAX = math.log(float(np.finfo(float).max))

_MIN_BRENT_RTOL = 4.0 * _FLOAT_EPS

_DEFAULT_INVERSE_XTOL = 5e-14
_DEFAULT_INVERSE_RTOL = 1e-13
_DEFAULT_MAX_BRACKET_STEPS = 256
_DEFAULT_MAX_ITERATIONS = 1000

_DEFAULT_RESIDUAL_FACTOR = 1e-9


# ============================================================================
# VALIDATION DES ENTRÉES
# ============================================================================

def _finite_float(
    value: Any,
    name: str,
) -> float:
    """
    Convertit une entrée en float et refuse NaN et infini.

    Les types numériques convertibles en float sont acceptés.

    Les booléens sont refusés explicitement, même si Python les
    considère comme des sous-types de int.

    La conversion en float Python ne garantit pas la conservation
    d'une précision supérieure à celle du float64 usuel.
    """

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"{name} doit être un nombre réel, pas un booléen."
        )

    try:
        result = float(value)

    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            f"{name} doit être un nombre réel."
        ) from exc

    if not math.isfinite(result):
        raise ValueError(
            f"{name} doit être fini. Valeur reçue : {value!r}."
        )

    return result


def _positive_float(
    value: Any,
    name: str,
) -> float:
    """Valide un flottant strictement positif."""

    result = _finite_float(
        value,
        name,
    )

    if result <= 0.0:
        raise ValueError(
            f"{name} doit être strictement positif."
        )

    return result


def _nonnegative_float(
    value: Any,
    name: str,
) -> float:
    """Valide un flottant positif ou nul."""

    result = _finite_float(
        value,
        name,
    )

    if result < 0.0:
        raise ValueError(
            f"{name} doit être positif ou nul."
        )

    return result


def _integer_value(
    value: Any,
    name: str,
) -> int:
    """
    Valide un entier Python ou NumPy.

    Les flottants entiers, comme 3.0, sont refusés.
    Les booléens sont refusés.
    """

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"{name} doit être un entier, pas un booléen."
        )

    if not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} doit être un entier."
        )

    return int(value)


def _validate_integer(
    value: Any,
    name: str,
    minimum: int = 0,
) -> int:
    """
    Valide un entier avec une borne inférieure.

    Les entiers NumPy sont acceptés.

    Les booléens et les flottants sont refusés.
    """

    result = _integer_value(
        value,
        name,
    )

    if result < minimum:
        raise ValueError(
            f"{name} doit être supérieur ou égal à {minimum}."
        )

    return result


def _safe_exp(
    logarithm: float,
) -> float:
    """
    Calcule exp(logarithm) avec gestion explicite des limites float64.

    Si l'exponentielle est inférieure au plus petit flottant positif
    représentable, retourne zéro.

    Si elle dépasse la capacité float64, retourne +inf.

    Les valeurs sous-normales sont conservées lorsqu'elles sont
    représentables.

    Lorsque le résultat vaut zéro par sous-flux, les logarithmes
    originaux doivent être conservés pour garder l'information
    sur la distance à l'horizon.
    """

    logarithm = _finite_float(
        logarithm,
        "logarithm",
    )

    if logarithm < _LOG_FLOAT_SUBNORMAL:
        return 0.0

    if logarithm > _LOG_FLOAT_MAX:
        return float("inf")

    try:
        return math.exp(logarithm)

    except OverflowError:
        return float("inf")


def _logsumexp_two(
    x: float,
    y: float,
) -> float:
    """
    Calcule log(exp(x)+exp(y)) sans exponentiation excessive.

    Cette fonction est notamment utilisée par les contrôles
    de cohérence de la transformation logistique.
    """

    x = _finite_float(x, "x")
    y = _finite_float(y, "y")

    maximum = max(x, y)

    return maximum + math.log1p(
        math.exp(min(x, y) - maximum)
    )


# ============================================================================
# RÉSULTAT DÉTAILLÉ DE L'INVERSION
# ============================================================================

@dataclass(frozen=True)
class KerrRadialInverse:
    """
    Résultat détaillé de l'inversion de r*.

    Attributs
    ---------

    r :
        Coordonnée radiale représentable en float64.

    eps_minus :
        Distance r-r_- calculée depuis la variable logarithmique.

    eps_plus :
        Distance r_+-r calculée depuis la variable logarithmique.

    log_eps_minus :
        Logarithme de la distance à l'horizon interne.

    log_eps_plus :
        Logarithme de la distance à l'horizon externe.

    residual :
        Résidu r*(z_solution)-r*_demandé.

        Ce résidu est calculé dans la variable logarithmique z.
        Il n'est pas nécessairement égal au résidu obtenu après
        réinjection de la coordonnée r arrondie.

    branch :
        Branche asymptotique dominante :
            inner_horizon_asymptotic
            outer_horizon_asymptotic
            central_region

    representable_interior :
        Indique si la coordonnée r retournée reste strictement
        comprise entre les deux horizons en précision float64.

    z :
        Valeur de la variable logarithmique :
            z = log(eps_minus/eps_plus)

    iterations :
        Nombre d'itérations rapporté par le solveur.

    function_calls :
        Nombre d'évaluations de la fonction rapporté par le solveur.

    converged :
        Indique si scipy.optimize.brentq a signalé une convergence.
    """

    r: float

    eps_minus: float
    eps_plus: float

    log_eps_minus: float
    log_eps_plus: float

    residual: float

    branch: str

    representable_interior: bool

    z: float

    iterations: int

    function_calls: int

    converged: bool


# ============================================================================
# PARAMÈTRES DE KERR
# ============================================================================

@dataclass(frozen=True)
class KerrParameters:
    """
    Paramètres d'un trou noir de Kerr sous-critique.

    Paramètres
    ----------

    M :
        Masse géométrique.

    a :
        Paramètre de spin dimensionnel.

    Contrainte :
        M > 0
        0 <= a < M

    Attention
    ---------

    La classe autorise a=0 pour les propriétés géométriques
    générales.

    Les méthodes de coordonnée tortue inter-horizons exigent
    strictement 0<a<M.
    """

    M: float = 1.0
    a: float = 0.9

    def __post_init__(self) -> None:

        M = _positive_float(
            self.M,
            "M",
        )

        a = _nonnegative_float(
            self.a,
            "a",
        )

        if a >= M:
            raise ValueError(
                "Le spin doit vérifier 0 <= a < M. "
                f"Valeurs reçues : a={a}, M={M}."
            )

        object.__setattr__(
            self,
            "M",
            M,
        )

        object.__setattr__(
            self,
            "a",
            a,
        )

    # ------------------------------------------------------------------------
    # PARAMÈTRES SANS DIMENSION
    # ------------------------------------------------------------------------

    @property
    def spin_ratio(self) -> float:
        """Rapport sans dimension chi=a/M."""

        return self.a / self.M

    @property
    def is_schwarzschild_limit(self) -> bool:
        """Indique si a=0."""

        return self.a == 0.0

    @property
    def is_extremal_limit(self) -> bool:
        """Indique si le paramètre atteint exactement a=M."""

        return self.a == self.M

    @property
    def has_two_distinct_horizons(self) -> bool:
        """Indique si deux horizons distincts sont présents."""

        return 0.0 < self.a < self.M

    # ------------------------------------------------------------------------
    # GÉOMÉTRIE DES HORIZONS
    # ------------------------------------------------------------------------

    @property
    def discriminant(self) -> float:
        """
        Racine sqrt(M²-a²).

        La factorisation :
            sqrt((M-a)(M+a))

        réduit les risques de perte de précision par soustraction
        de deux grands carrés proches.
        """

        product = (self.M - self.a) * (self.M + self.a)

        if product < 0.0:
            raise ArithmeticError(
                "Discriminant Kerr négatif."
            )

        if not math.isfinite(product):
            raise OverflowError(
                "Débordement du produit utilisé pour le discriminant."
            )

        return float(math.sqrt(product))

    @property
    def r_plus(self) -> float:
        """Rayon de l'horizon externe."""

        result = self.M + self.discriminant

        if not math.isfinite(result):
            raise OverflowError(
                "Le rayon de l'horizon externe n'est pas représentable."
            )

        return result

    @property
    def r_minus(self) -> float:
        """
        Rayon de l'horizon interne.

        La forme rationalisée :
            r_- = a²/(M+sqrt(M²-a²))

        limite les pertes de précision lorsque a/M est faible.
        """

        if self.a == 0.0:
            return 0.0

        d = self.discriminant

        numerator = self.a * self.a
        denominator = self.M + d

        result = numerator / denominator

        if not math.isfinite(result):
            raise FloatingPointError(
                "Le rayon de l'horizon interne n'est pas fini."
            )

        return result

    @property
    def horizon_gap(self) -> float:
        """Écart radial r_+-r_-."""

        return 2.0 * self.discriminant

    @property
    def horizon_gap_ratio(self) -> float:
        """Écart entre horizons rapporté à la masse."""

        return self.horizon_gap / self.M

    def horizon_radii(self) -> Tuple[float, float]:
        """Retourne le couple (r_-, r_+)."""

        return (
            self.r_minus,
            self.r_plus,
        )

    # ------------------------------------------------------------------------
    # GRAVITÉS DE SURFACE
    # ------------------------------------------------------------------------

    @property
    def kappa_plus(self) -> float:
        """
        Magnitude positive de la gravité de surface externe.

        kappa_+ = (r_+-r_-)/(2(r_+²+a²))
        """

        gap = self.horizon_gap

        denominator = 2.0 * (
            self.r_plus**2 + self.a**2
        )

        if denominator <= 0.0:
            raise ArithmeticError(
                "Dénominateur non positif pour kappa_plus."
            )

        result = gap / denominator

        if not math.isfinite(result):
            raise FloatingPointError(
                "kappa_plus non finie."
            )

        return float(result)

    @property
    def kappa_minus(self) -> float:
        """
        Magnitude positive de la gravité de surface interne.

        Cette propriété exige deux horizons distincts.
        """

        self._require_inter_horizon_geometry()

        gap = self.horizon_gap

        denominator = 2.0 * (
            self.r_minus**2 + self.a**2
        )

        if denominator <= 0.0:
            raise ZeroDivisionError(
                "La gravité de surface interne n'est pas définie."
            )

        result = gap / denominator

        if not math.isfinite(result):
            raise FloatingPointError(
                "kappa_minus non finie."
            )

        return float(result)

    @property
    def kappa_minus_signed(self) -> float:
        """
        Convention signée pour l'horizon interne.

        La magnitude positive est disponible dans kappa_minus.
        """

        return -self.kappa_minus

    # ------------------------------------------------------------------------
    # VITESSES ANGULAIRES DES HORIZONS
    # ------------------------------------------------------------------------

    @property
    def omega_H_plus(self) -> float:
        """Vitesse angulaire de l'horizon externe."""

        denominator = (
            self.r_plus**2 + self.a**2
        )

        if denominator <= 0.0:
            raise ArithmeticError(
                "Dénominateur non positif pour omega_H_plus."
            )

        result = self.a / denominator

        if not math.isfinite(result):
            raise FloatingPointError(
                "omega_H_plus non finie."
            )

        return result

    @property
    def omega_H_minus(self) -> float:
        """
        Vitesse angulaire de l'horizon interne.

        Pour a=0, retourne zéro : il s'agit de la limite
        géométrique de la vitesse angulaire, et non d'une
        affirmation sur l'existence d'un horizon interne distinct.
        """

        if self.a == 0.0:
            return 0.0

        denominator = (
            self.r_minus**2 + self.a**2
        )

        if denominator <= 0.0:
            raise ArithmeticError(
                "Dénominateur non positif pour omega_H_minus."
            )

        result = self.a / denominator

        if not math.isfinite(result):
            raise FloatingPointError(
                "omega_H_minus non finie."
            )

        return result

    # ------------------------------------------------------------------------
    # FONCTIONS MÉTRIQUES
    # ------------------------------------------------------------------------

    def delta(self, r: float) -> float:
        """
        Fonction métrique :
            Delta(r)=(r-r_+)(r-r_-)

        La factorisation est conservée afin d'éviter l'évaluation
        directe de r²-2Mr+a².
        """

        r = _finite_float(
            r,
            "r",
        )

        return (
            (r - self.r_plus)
            * (r - self.r_minus)
        )

    def delta_from_offsets(
        self,
        eps_minus: float,
        eps_plus: float,
    ) -> float:
        """
        Évalue Delta à partir des distances aux horizons.

        Dans la région inter-horizons :
            Delta = -eps_minus*eps_plus

        Cette représentation évite certaines soustractions
        proches des horizons.
        """

        eps_minus = _nonnegative_float(
            eps_minus,
            "eps_minus",
        )

        eps_plus = _nonnegative_float(
            eps_plus,
            "eps_plus",
        )

        return -eps_minus * eps_plus

    # ------------------------------------------------------------------------
    # VALIDATION DU DOMAINE
    # ------------------------------------------------------------------------

    def _require_inter_horizon_geometry(self) -> None:
        """
        Exige deux horizons distincts.

        Le cas a=0 est exclu des méthodes inter-horizons.
        """

        if not self.has_two_distinct_horizons:
            raise ValueError(
                "La coordonnée tortue inter-horizons exige "
                "0 < a < M. Le cas a=0 ne possède pas deux "
                "horizons distincts dans cette représentation."
            )

    def _validate_inter_horizon_radius(
        self,
        r: float,
    ) -> float:
        """Valide r dans l'intervalle strict r_- < r < r_+."""

        self._require_inter_horizon_geometry()

        r = _finite_float(
            r,
            "r",
        )

        if not (
            self.r_minus < r < self.r_plus
        ):
            raise ValueError(
                f"r={r:.17g} hors de l'intervalle inter-horizons "
                f"({self.r_minus:.17g}, {self.r_plus:.17g})."
            )

        return r

    # ------------------------------------------------------------------------
    # COORDONNÉE TORTUE DIRECTE
    # ------------------------------------------------------------------------

    def r_star_from_r(
        self,
        r: float,
    ) -> float:
        """
        Coordonnée tortue analytique dans la région inter-horizons.

        Convention conservée :

            r* = r
                 + [1/(2 kappa_+)] ln(r_+-r)
                 - [1/(2 kappa_-)] ln(r-r_-)

        Les arguments logarithmiques ont les dimensions d'une
        longueur. Cette expression fixe implicitement une échelle
        de référence de longueur égale à l'unité utilisée pour M.

        Un changement de cette échelle ajoute une constante à r*.

        Monotonie :
            dr*/dr < 0

        Limites :
            r -> r_+ : r* -> -infini
            r -> r_- : r* -> +infini
        """

        r = self._validate_inter_horizon_radius(
            r
        )

        kp = self.kappa_plus
        km = self.kappa_minus

        if kp <= 0.0 or km <= 0.0:
            raise ArithmeticError(
                "Gravité de surface non positive."
            )

        eps_plus = self.r_plus - r
        eps_minus = r - self.r_minus

        if eps_plus <= 0.0 or eps_minus <= 0.0:
            raise ArithmeticError(
                "Distance à un horizon non positive."
            )

        result = (
            r
            + math.log(eps_plus) / (2.0 * kp)
            - math.log(eps_minus) / (2.0 * km)
        )

        if not math.isfinite(result):
            raise FloatingPointError(
                "La coordonnée tortue a produit une valeur non finie."
            )

        return float(result)

    # ------------------------------------------------------------------------
    # DÉRIVÉE DE LA COORDONNÉE TORTUE
    # ------------------------------------------------------------------------

    def dr_star_dr(
        self,
        r: float,
    ) -> float:
        """
        Dérivée analytique de r* par rapport à r.

        dr*/dr =
            1 - 1/[2 kappa_+(r_+-r)]
              - 1/[2 kappa_-(r-r_-)]

        Dans le domaine inter-horizons, cette dérivée est négative.
        """

        r = self._validate_inter_horizon_radius(
            r
        )

        eps_plus = self.r_plus - r
        eps_minus = r - self.r_minus

        result = (
            1.0
            - 1.0 / (2.0 * self.kappa_plus * eps_plus)
            - 1.0 / (2.0 * self.kappa_minus * eps_minus)
        )

        if not math.isfinite(result):
            raise FloatingPointError(
                "Dérivée de la coordonnée tortue non finie."
            )

        return float(result)

    def dr_dr_star(
        self,
        r: float,
    ) -> float:
        """
        Dérivée inverse dr/dr*.

        Cette fonction retourne l'inverse de dr*/dr.
        """

        derivative = self.dr_star_dr(
            r
        )

        if derivative == 0.0:
            raise ZeroDivisionError(
                "Dérivée dr*/dr nulle."
            )

        return 1.0 / derivative

    # ------------------------------------------------------------------------
    # TRANSFORMATION LOGISTIQUE STABLE
    # ------------------------------------------------------------------------

    @staticmethod
    def _logistic_logs(
        z: float,
        log_span: float,
    ) -> Tuple[float, float]:
        """
        Calcule les logarithmes des distances aux horizons.

        Variable :
            z = ln(eps_minus/eps_plus)

        Avec :
            eps_minus = span * sigmoid(z)
            eps_plus  = span * (1-sigmoid(z))

        Retour :
            log_eps_minus
            log_eps_plus

        Formules stables :

        Pour z >= 0 :
            log(sigmoid(z)) = -log(1+exp(-z))
            log(1-sigmoid(z)) = -z-log(1+exp(-z))

        Pour z < 0 :
            log(sigmoid(z)) = z-log(1+exp(z))
            log(1-sigmoid(z)) = -log(1+exp(z))

        CORRECTION IMPORTANTE
        ---------------------

        Sur la branche z >= 0, le terme correct est :

            correction = log1p(exp(-z))

            log_x = -correction
            log_one_minus_x = -z-correction

        Il ne faut pas remplacer correction par :

            z + log1p(exp(-z))

        Cette dernière expression introduit un terme z
        supplémentaire et fausse les distances reconstruites
        sur toute la branche positive.

        La différence est particulièrement importante lorsque
        z devient grand : log_eps_plus doit alors décroître
        approximativement comme log_span-z.
        """

        z = _finite_float(
            z,
            "z",
        )

        log_span = _finite_float(
            log_span,
            "log_span",
        )

        if z >= 0.0:

            correction = math.log1p(
                math.exp(-z)
            )

            log_x = -correction

            log_one_minus_x = (
                -z - correction
            )

        else:

            correction = math.log1p(
                math.exp(z)
            )

            log_x = (
                z - correction
            )

            log_one_minus_x = -correction

        log_eps_minus = (
            log_span + log_x
        )

        log_eps_plus = (
            log_span + log_one_minus_x
        )

        return (
            float(log_eps_minus),
            float(log_eps_plus),
        )

    def _radial_coordinate_from_logs(
        self,
        log_eps_minus: float,
        log_eps_plus: float,
    ) -> float:
        """
        Reconstruit r depuis les logarithmes des distances.

        La reconstruction se fait depuis l'horizon le plus proche :

            r = r_- + eps_minus

        ou :

            r = r_+ - eps_plus

        Cette stratégie limite les pertes de précision.

        Si l'exponentielle sous-déborde, la distance flottante
        peut devenir nulle. Les logarithmes restent alors la
        représentation informative de la distance.
        """

        log_eps_minus = _finite_float(
            log_eps_minus,
            "log_eps_minus",
        )

        log_eps_plus = _finite_float(
            log_eps_plus,
            "log_eps_plus",
        )

        if log_eps_minus <= log_eps_plus:

            eps_minus = _safe_exp(
                log_eps_minus
            )

            r_value = (
                self.r_minus + eps_minus
            )

        else:

            eps_plus = _safe_exp(
                log_eps_plus
            )

            r_value = (
                self.r_plus - eps_plus
            )

        if not math.isfinite(r_value):
            raise FloatingPointError(
                "La reconstruction de r a produit une valeur non finie."
            )

        return float(r_value)

    def _r_star_from_log_offsets(
        self,
        log_eps_minus: float,
        log_eps_plus: float,
    ) -> float:
        """
        Évalue r* directement depuis les distances logarithmiques.

        Cette méthode ne requiert pas de reconstruire des distances
        susceptibles de devenir sous-normales ou nulles en float64.
        """

        r_value = self._radial_coordinate_from_logs(
            log_eps_minus,
            log_eps_plus,
        )

        result = (
            r_value
            + log_eps_plus / (2.0 * self.kappa_plus)
            - log_eps_minus / (2.0 * self.kappa_minus)
        )

        if not math.isfinite(result):
            raise FloatingPointError(
                "Évaluation logarithmique de r* non finie."
            )

        return float(result)

    # ------------------------------------------------------------------------
    # INVERSION NUMÉRIQUE DÉTAILLÉE
    # ------------------------------------------------------------------------

    def r_from_r_star_detailed(
        self,
        r_star: float,
        *,
        xtol: float = _DEFAULT_INVERSE_XTOL,
        rtol: float = _DEFAULT_INVERSE_RTOL,
        max_bracket_steps: int = _DEFAULT_MAX_BRACKET_STEPS,
        max_iterations: int = _DEFAULT_MAX_ITERATIONS,
        residual_tolerance: Optional[float] = None,
    ) -> KerrRadialInverse:
        """
        Inversion contrôlée de r*(r).

        Variable interne :
            z = ln[(r-r_-)/(r_+-r)]

        Fraction logistique :
            x = 1/(1+exp(-z))

        Distances :
            eps_minus = (r_+-r_-)*x
            eps_plus  = (r_+-r_-)*(1-x)

        La fonction r*(z) est monotone décroissante.

        Le zéro de r* n'est jamais utilisé pour sélectionner une
        branche géométrique.

        L'encadrement est élargi progressivement jusqu'à contenir
        la racine.

        La sortie conserve les distances aux horizons sous forme
        logarithmique, même lorsque r s'arrondit à un horizon.
        """

        self._require_inter_horizon_geometry()

        target = _finite_float(
            r_star,
            "r_star",
        )

        xtol = _positive_float(
            xtol,
            "xtol",
        )

        rtol = _finite_float(
            rtol,
            "rtol",
        )

        if rtol < _MIN_BRENT_RTOL:
            raise ValueError(
                "rtol doit être supérieur ou égal à "
                f"4*epsilon_machine ({_MIN_BRENT_RTOL:.17g})."
            )

        max_bracket_steps = _validate_integer(
            max_bracket_steps,
            "max_bracket_steps",
            minimum=1,
        )

        max_iterations = _validate_integer(
            max_iterations,
            "max_iterations",
            minimum=1,
        )

        if residual_tolerance is not None:
            residual_tolerance = _positive_float(
                residual_tolerance,
                "residual_tolerance",
            )

        span = self.horizon_gap

        if span <= 0.0 or not math.isfinite(span):
            raise ArithmeticError(
                "Intervalle inter-horizons dégénéré ou non fini."
            )

        log_span = math.log(span)

        inv_2kp = 1.0 / (
            2.0 * self.kappa_plus
        )

        inv_2km = 1.0 / (
            2.0 * self.kappa_minus
        )

        if not (
            math.isfinite(inv_2kp)
            and math.isfinite(inv_2km)
        ):
            raise FloatingPointError(
                "Coefficient logarithmique non fini."
            )

        def evaluate_z(
            z: float,
        ) -> float:
            """
            Évalue r*(z) sans reconstruire les distances
            par soustraction directe.
            """

            log_eps_minus, log_eps_plus = (
                self._logistic_logs(
                    z,
                    log_span,
                )
            )

            r_value = self._radial_coordinate_from_logs(
                log_eps_minus,
                log_eps_plus,
            )

            result = (
                r_value
                + inv_2kp * log_eps_plus
                - inv_2km * log_eps_minus
            )

            if not math.isfinite(result):
                raise FloatingPointError(
                    f"r*(z) non fini pour z={z}."
                )

            return float(result)

        def objective(
            z: float,
        ) -> float:

            result = evaluate_z(z) - target

            if not math.isfinite(result):
                raise FloatingPointError(
                    f"Fonction objectif non finie pour z={z}."
                )

            return float(result)

        # --------------------------------------------------------------------
        # 1. Encadrement initial
        # --------------------------------------------------------------------

        z_low = -8.0
        z_high = 8.0

        f_low = objective(
            z_low
        )

        f_high = objective(
            z_high
        )

        # --------------------------------------------------------------------
        # 2. Extension de la borne inférieure
        # --------------------------------------------------------------------

        lower_steps = 0

        while (
            f_low <= 0.0
            and lower_steps < max_bracket_steps
        ):

            z_low *= 2.0

            if not math.isfinite(z_low):
                raise OverflowError(
                    "Débordement pendant l'extension "
                    "de la borne logarithmique inférieure."
                )

            f_low = objective(
                z_low
            )

            lower_steps += 1

        # --------------------------------------------------------------------
        # 3. Extension de la borne supérieure
        # --------------------------------------------------------------------

        upper_steps = 0

        while (
            f_high >= 0.0
            and upper_steps < max_bracket_steps
        ):

            z_high *= 2.0

            if not math.isfinite(z_high):
                raise OverflowError(
                    "Débordement pendant l'extension "
                    "de la borne logarithmique supérieure."
                )

            f_high = objective(
                z_high
            )

            upper_steps += 1

        # --------------------------------------------------------------------
        # 4. Vérification de l'encadrement
        # --------------------------------------------------------------------

        if not (
            f_low > 0.0
            and f_high < 0.0
        ):
            raise RuntimeError(
                "Impossible d'encadrer la racine de r*(z). "
                f"z_low={z_low}, "
                f"z_high={z_high}, "
                f"f_low={f_low}, "
                f"f_high={f_high}, "
                f"cible={target}."
            )

        # --------------------------------------------------------------------
        # 5. Résolution
        # --------------------------------------------------------------------

        z_solution, solver_result = brentq(
            objective,
            z_low,
            z_high,
            xtol=xtol,
            rtol=rtol,
            maxiter=max_iterations,
            full_output=True,
            disp=True,
        )

        z_solution = float(
            z_solution
        )

        if not solver_result.converged:
            raise RuntimeError(
                "Le solveur brentq n'a pas convergé."
            )

        # --------------------------------------------------------------------
        # 6. Distances logarithmiques
        # --------------------------------------------------------------------

        log_eps_minus, log_eps_plus = (
            self._logistic_logs(
                z_solution,
                log_span,
            )
        )

        eps_minus = _safe_exp(
            log_eps_minus
        )

        eps_plus = _safe_exp(
            log_eps_plus
        )

        # --------------------------------------------------------------------
        # 7. Reconstruction de r
        # --------------------------------------------------------------------

        r_value = self._radial_coordinate_from_logs(
            log_eps_minus,
            log_eps_plus,
        )

        representable = (
            self.r_minus < r_value < self.r_plus
        )

        # --------------------------------------------------------------------
        # 8. Classification asymptotique
        # --------------------------------------------------------------------

        if log_eps_minus < log_eps_plus:

            branch = "inner_horizon_asymptotic"

        elif log_eps_plus < log_eps_minus:

            branch = "outer_horizon_asymptotic"

        else:

            branch = "central_region"

        # --------------------------------------------------------------------
        # 9. Résidu
        # --------------------------------------------------------------------

        residual = float(
            evaluate_z(z_solution) - target
        )

        if residual_tolerance is None:

            tolerance = (
                _DEFAULT_RESIDUAL_FACTOR
                * max(1.0, abs(target))
            )

        else:

            tolerance = residual_tolerance

        if abs(residual) > tolerance:
            raise RuntimeError(
                "Résidu excessif après inversion : "
                f"|résidu|={abs(residual):.6e}, "
                f"tolérance={tolerance:.6e}."
            )

        # --------------------------------------------------------------------
        # 10. Résultat structuré
        # --------------------------------------------------------------------

        return KerrRadialInverse(
            r=float(r_value),

            eps_minus=float(eps_minus),
            eps_plus=float(eps_plus),

            log_eps_minus=float(log_eps_minus),
            log_eps_plus=float(log_eps_plus),

            residual=float(residual),

            branch=branch,

            representable_interior=bool(
                representable
            ),

            z=float(z_solution),

            iterations=int(
                solver_result.iterations
            ),

            function_calls=int(
                solver_result.function_calls
            ),

            converged=bool(
                solver_result.converged
            ),
        )

    # ------------------------------------------------------------------------
    # INTERFACE HISTORIQUE
    # ------------------------------------------------------------------------

    def r_from_r_star(
        self,
        r_star: float,
    ) -> float:
        """
        Interface historique : retourne uniquement r.

        Pour les calculs asymptotiques, utiliser de préférence
        r_from_r_star_detailed() afin de conserver les informations
        logarithmiques sur les distances aux horizons.
        """

        return self.r_from_r_star_detailed(
            r_star
        ).r


# ============================================================================
# CONSTANTE DE SÉPARATION DE CARTER
# ============================================================================

def carter_separation_constant(
    l: int,
    m: int,
    a: float,
    omega: float,
    mu: float = 0.0,
) -> float:
    """
    Constante de séparation angulaire de Carter lambda_lm.

    Approximation perturbative d'ordre c², avec :

        c² = a²(omega²-mu²)

    Convention conservée :

        lambda = E_lm + a² omega² - 2 a m omega

    Approximation de la valeur propre angulaire :

        E_lm ≈ l(l+1) - c_lm*c²

    Le coefficient c_lm est conservé conformément au fichier initial.

    Limites
    -------

    Cette expression n'est pas un solveur exact de l'équation
    angulaire sphéroïdale.

    Sa validité quantitative doit être contrôlée lorsque |c²|
    devient grand.

    La formule dépend de la convention adoptée pour la constante
    de séparation. Elle doit être comparée à celle de l'équation
    radiale utilisée dans integrate_modes.py.
    """

    l = _validate_integer(
        l,
        "l",
        minimum=0,
    )

    m = _integer_value(
        m,
        "m",
    )

    if abs(m) > l:
        raise ValueError(
            f"Le nombre azimutal m={m} doit vérifier |m| <= l={l}."
        )

    a = _nonnegative_float(
        a,
        "a",
    )

    omega = _finite_float(
        omega,
        "omega",
    )

    mu = _nonnegative_float(
        mu,
        "mu",
    )

    # ------------------------------------------------------------------------
    # Paramètre sphéroïdal
    # ------------------------------------------------------------------------

    c2 = a**2 * (
        omega**2 - mu**2
    )

    if not math.isfinite(c2):
        raise FloatingPointError(
            "Le paramètre c² est non fini."
        )

    # ------------------------------------------------------------------------
    # Valeur propre sphérique de référence
    # ------------------------------------------------------------------------

    lam_0 = float(
        l * (l + 1)
    )

    # ------------------------------------------------------------------------
    # Coefficient perturbatif conservé
    # ------------------------------------------------------------------------

    if l == 0:

        c_lm = 1.0 / 3.0

    else:

        numerator = 2.0 * (
            l**2 + l - 3.0 * m**2
        )

        denominator = (
            (2.0 * l - 1.0)
            * (2.0 * l + 3.0)
        )

        c_lm = (
            1.0 - numerator / denominator
        ) / 2.0

    # ------------------------------------------------------------------------
    # Approximation de la valeur propre
    # ------------------------------------------------------------------------

    e_lm = (
        lam_0 - c_lm * c2
    )

    # ------------------------------------------------------------------------
    # Convention de Carter conservée
    # ------------------------------------------------------------------------

    lambda_carter = (
        e_lm
        + a**2 * omega**2
        - 2.0 * a * m * omega
    )

    if not math.isfinite(lambda_carter):
        raise FloatingPointError(
            "Constante de Carter non finie."
        )

    return float(
        lambda_carter
    )


# ============================================================================
# POTENTIEL EFFECTIF DE SCHRÖDINGER
# ============================================================================

def effective_schrodinger_potential(
    r: float,
    params: KerrParameters,
    omega: float,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
) -> float:
    """
    Potentiel effectif W(r) dans :

        d²psi/dr*² + W(r) psi = 0

    Transformation radiale annoncée :

        psi(r) = sqrt(r²+a²) R_lm(r)

    Formule conservée du modèle initial :

        Delta = (r-r_+)(r-r_-)

        H_r = (r²+a²)omega - am

        U_kin =
            [H_r² - Delta(mu²r²+lambda)]/(r²+a²)²

        V_geom =
            Delta * [
                (2Mr-2a²)(r²+a²)
                + 3a²Delta
            ]/(r²+a²)^4

        W = U_kin - V_geom

    ATTENTION
    ---------

    Cette expression est conservée sans prétendre que sa validité
    physique est définitivement établie.

    Sa validation exige de vérifier :
        1. l'équation radiale de départ ;
        2. la définition exacte de lambda ;
        3. la transformation de R vers psi ;
        4. les termes géométriques induits ;
        5. la cohérence avec integrate_modes.py.
    """

    if not isinstance(
        params,
        KerrParameters,
    ):
        raise TypeError(
            "params doit être une instance de KerrParameters."
        )

    r = _finite_float(
        r,
        "r",
    )

    omega = _finite_float(
        omega,
        "omega",
    )

    mu = _nonnegative_float(
        mu,
        "mu",
    )

    if r <= 0.0:
        raise ValueError(
            "Le potentiel est évalué ici pour r > 0."
        )

    # ------------------------------------------------------------------------
    # Paramètres géométriques
    # ------------------------------------------------------------------------

    a = params.a
    M = params.M

    delta = params.delta(
        r
    )

    r2_a2 = (
        r**2 + a**2
    )

    if r2_a2 <= 0.0:
        raise ArithmeticError(
            "r²+a² doit être strictement positif."
        )

    # ------------------------------------------------------------------------
    # Constante de séparation
    # ------------------------------------------------------------------------

    lam = carter_separation_constant(
        l=l,
        m=m,
        a=a,
        omega=omega,
        mu=mu,
    )

    # ------------------------------------------------------------------------
    # Terme cinématique
    # ------------------------------------------------------------------------

    H_r = (
        r2_a2 * omega
        - a * m
    )

    numerator_kin = (
        H_r**2
        - delta * (
            mu**2 * r**2 + lam
        )
    )

    denominator_kin = (
        r2_a2**2
    )

    U_kin = (
        numerator_kin
        / denominator_kin
    )

    # ------------------------------------------------------------------------
    # Terme géométrique
    # ------------------------------------------------------------------------

    geometric_bracket = (
        (2.0 * M * r - 2.0 * a**2)
        * r2_a2
        + 3.0 * a**2 * delta
    )

    V_geom = (
        delta
        * geometric_bracket
        / r2_a2**4
    )

    # ------------------------------------------------------------------------
    # Potentiel final
    # ------------------------------------------------------------------------

    result = (
        U_kin - V_geom
    )

    if not math.isfinite(result):
        raise FloatingPointError(
            "Potentiel non fini pour "
            f"r={r}, omega={omega}, "
            f"l={l}, m={m}, mu={mu}."
        )

    return float(
        result
    )


# ============================================================================
# DIAGNOSTICS RADIAUX
# ============================================================================

def radial_diagnostics(
    params: KerrParameters,
    omega: float,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
) -> Dict[str, Any]:
    """
    Résumé analytique des échelles de Kerr et des fréquences
    de corotation aux deux horizons.

    Les fréquences locales sont définies par :

        k_+ = omega - m*Omega_H^+
        k_- = omega - m*Omega_H^-

    La fonction rapporte également :
        - les rayons des horizons ;
        - leur séparation ;
        - les gravités de surface ;
        - le rapport de spin ;
        - la constante de Carter approximative.

    Pour a=0, les propriétés géométriques externes restent
    accessibles, mais le diagnostic inter-horizons rapporte
    explicitement l'absence de second horizon distinct.
    """

    if not isinstance(
        params,
        KerrParameters,
    ):
        raise TypeError(
            "params doit être une instance de KerrParameters."
        )

    omega = _finite_float(
        omega,
        "omega",
    )

    mu = _nonnegative_float(
        mu,
        "mu",
    )

    m = _integer_value(
        m,
        "m",
    )

    # ------------------------------------------------------------------------
    # Validation de la constante de séparation
    # ------------------------------------------------------------------------

    lambda_approx = carter_separation_constant(
        l=l,
        m=m,
        a=params.a,
        omega=omega,
        mu=mu,
    )

    # ------------------------------------------------------------------------
    # Fréquence externe
    # ------------------------------------------------------------------------

    k_plus = (
        omega
        - m * params.omega_H_plus
    )

    # ------------------------------------------------------------------------
    # Structure commune
    # ------------------------------------------------------------------------

    result: Dict[str, Any] = {
        "module_version": MODULE_VERSION,

        "M": params.M,
        "a": params.a,
        "spin_ratio": params.spin_ratio,

        "r_plus": params.r_plus,
        "r_minus": params.r_minus,

        "horizon_gap": params.horizon_gap,
        "horizon_gap_ratio": params.horizon_gap_ratio,

        "omega_H_plus": params.omega_H_plus,
        "k_plus": float(k_plus),

        "lambda_carter_approx": float(
            lambda_approx
        ),

        "has_two_distinct_horizons": (
            params.has_two_distinct_horizons
        ),

        "inter_horizon_available": (
            params.has_two_distinct_horizons
        ),
    }

    # ------------------------------------------------------------------------
    # Cas sans horizon interne distinct
    # ------------------------------------------------------------------------

    if not params.has_two_distinct_horizons:

        result.update({
            "kappa_plus_magnitude": params.kappa_plus,
            "kappa_minus_magnitude": None,
            "kappa_minus_signed": None,
            "omega_H_minus": None,
            "k_minus": None,
            "inter_horizon_status": (
                "unavailable_for_a_zero"
            ),
        })

        return result

    # ------------------------------------------------------------------------
    # Cas Kerr avec deux horizons distincts
    # ------------------------------------------------------------------------

    k_minus = (
        omega
        - m * params.omega_H_minus
    )

    result.update({
        "kappa_plus_magnitude": params.kappa_plus,
        "kappa_minus_magnitude": params.kappa_minus,
        "kappa_minus_signed": params.kappa_minus_signed,

        "omega_H_minus": params.omega_H_minus,

        "k_minus": float(k_minus),

        "inter_horizon_status": "available",
    })

    return result


# ============================================================================
# DIAGNOSTICS DE COORDONNÉE TORTUE
# ============================================================================

def tortoise_roundtrip_diagnostics(
    params: KerrParameters,
    radii: np.ndarray,
) -> Dict[str, Any]:
    """
    Évalue les erreurs de reconstruction sur un ensemble de rayons.

    Pour chaque rayon :
        r -> r* -> r_reconstruit

    Cette fonction mesure la cohérence numérique de l'aller-retour.

    Elle ne constitue pas une preuve de précision physique.

    Les points trop proches d'un horizon peuvent être exclus par
    la limite de représentabilité de float64.
    """

    if not isinstance(
        params,
        KerrParameters,
    ):
        raise TypeError(
            "params doit être une instance de KerrParameters."
        )

    params._require_inter_horizon_geometry()

    try:
        values = np.asarray(
            radii,
            dtype=float,
        )

    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            "radii doit être convertible en tableau numérique."
        ) from exc

    if values.ndim != 1:
        raise ValueError(
            "radii doit être un tableau unidimensionnel."
        )

    if values.size == 0:
        raise ValueError(
            "radii ne peut pas être vide."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "radii contient des valeurs non finies."
        )

    errors = []
    residuals = []
    excluded = 0

    for radius in values:

        if not (
            params.r_minus < radius < params.r_plus
        ):
            excluded += 1
            continue

        try:

            r_star = params.r_star_from_r(
                float(radius)
            )

            inverse = params.r_from_r_star_detailed(
                r_star
            )

            if not inverse.representable_interior:
                excluded += 1
                continue

            error = abs(
                inverse.r - float(radius)
            )

            errors.append(
                float(error)
            )

            residuals.append(
                abs(inverse.residual)
            )

        except (
            ValueError,
            ArithmeticError,
            RuntimeError,
            FloatingPointError,
            OverflowError,
        ):
            excluded += 1

    if errors:

        error_array = np.asarray(
            errors,
            dtype=float,
        )

        residual_array = np.asarray(
            residuals,
            dtype=float,
        )

        return {
            "requested_points": int(values.size),
            "tested_points": int(error_array.size),
            "excluded_points": int(excluded),

            "absolute_error_max": float(
                np.max(error_array)
            ),

            "absolute_error_mean": float(
                np.mean(error_array)
            ),

            "absolute_error_median": float(
                np.median(error_array)
            ),

            "residual_max": float(
                np.max(residual_array)
            ),

            "residual_mean": float(
                np.mean(residual_array)
            ),

            "status": "evaluated",
        }

    return {
        "requested_points": int(values.size),
        "tested_points": 0,
        "excluded_points": int(excluded),
        "absolute_error_max": None,
        "absolute_error_mean": None,
        "absolute_error_median": None,
        "residual_max": None,
        "residual_mean": None,
        "status": "no_representable_points",
    }


# ============================================================================
# DIAGNOSTICS DE MONOTONIE
# ============================================================================

def tortoise_monotonicity_diagnostics(
    params: KerrParameters,
    radii: np.ndarray,
) -> Dict[str, Any]:
    """
    Vérifie numériquement la monotonie de r*(r).

    La dérivée analytique est évaluée à chaque point.

    Dans la région inter-horizons :
        dr*/dr < 0

    Le diagnostic rapporte les dérivées et les éventuelles violations.
    """

    if not isinstance(
        params,
        KerrParameters,
    ):
        raise TypeError(
            "params doit être une instance de KerrParameters."
        )

    params._require_inter_horizon_geometry()

    try:
        values = np.asarray(
            radii,
            dtype=float,
        )

    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            "radii doit être convertible en tableau numérique."
        ) from exc

    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            "radii doit être un tableau unidimensionnel non vide."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "radii contient des valeurs non finies."
        )

    derivatives = np.asarray(
        [
            params.dr_star_dr(float(radius))
            for radius in values
        ],
        dtype=float,
    )

    finite = np.isfinite(
        derivatives
    )

    negative = (
        derivatives[finite] < 0.0
    )

    return {
        "point_count": int(values.size),

        "finite_derivative_count": int(
            np.count_nonzero(finite)
        ),

        "negative_derivative_count": int(
            np.count_nonzero(negative)
        ),

        "nonnegative_derivative_count": int(
            np.count_nonzero(
                derivatives[finite] >= 0.0
            )
        ),

        "derivative_min": (
            float(np.min(derivatives[finite]))
            if np.any(finite)
            else None
        ),

        "derivative_max": (
            float(np.max(derivatives[finite]))
            if np.any(finite)
            else None
        ),

        "strictly_decreasing_on_sample": bool(
            np.all(negative)
            and np.all(finite)
        ),

        "derivatives": derivatives.tolist(),
    }


# ============================================================================
# AUTO-VÉRIFICATION ALGÉBRIQUE
# ============================================================================

def _self_check() -> Dict[str, Any]:
    """
    Effectue des contrôles internes simples.

    Les contrôles portent sur :
        - les relations entre horizons ;
        - le signe de Delta inter-horizons ;
        - la monotonie de r* ;
        - les deux branches logarithmiques ;
        - l'aller-retour r -> r* -> r ;
        - les conventions de gravité de surface.

    Ces vérifications sont des contrôles de cohérence logicielle.
    Elles ne valident pas le modèle physique complet.
    """

    checks: Dict[str, bool] = {}

    parameters = KerrParameters(
        M=1.0,
        a=0.9,
    )

    checks["horizon_ordering"] = (
        parameters.r_minus < parameters.r_plus
    )

    checks["positive_horizon_gap"] = (
        parameters.horizon_gap > 0.0
    )

    checks["positive_outer_surface_gravity"] = (
        parameters.kappa_plus > 0.0
    )

    checks["positive_inner_surface_gravity_magnitude"] = (
        parameters.kappa_minus > 0.0
    )

    checks["negative_signed_inner_surface_gravity"] = (
        parameters.kappa_minus_signed < 0.0
    )

    midpoint = (
        parameters.r_minus + parameters.r_plus
    ) / 2.0

    checks["negative_delta_inside_horizons"] = (
        parameters.delta(midpoint) < 0.0
    )

    checks["negative_tortoise_derivative"] = (
        parameters.dr_star_dr(midpoint) < 0.0
    )

    # ------------------------------------------------------------------------
    # Vérification des logarithmes logistiques
    # ------------------------------------------------------------------------

    log_span = math.log(
        parameters.horizon_gap
    )

    logistic_test_values = (
        -700.0,
        -100.0,
        -8.0,
        -1.0,
        0.0,
        1.0,
        8.0,
        100.0,
        700.0,
    )

    for z in logistic_test_values:

        log_minus, log_plus = (
            parameters._logistic_logs(
                z,
                log_span,
            )
        )

        reconstructed_ratio = (
            log_minus - log_plus
        )

        checks[
            f"logistic_ratio_{z:+g}"
        ] = math.isclose(
            reconstructed_ratio,
            z,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

        log_total = _logsumexp_two(
            log_minus,
            log_plus,
        )

        checks[
            f"logistic_sum_{z:+g}"
        ] = math.isclose(
            log_total,
            log_span,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

    # ------------------------------------------------------------------------
    # Vérification explicite de la branche positive
    # ------------------------------------------------------------------------

    positive_branch_ok = True

    for z in (1.0, 8.0, 100.0, 700.0):

        log_minus, log_plus = (
            parameters._logistic_logs(
                z,
                log_span,
            )
        )

        expected_correction = math.log1p(
            math.exp(-z)
        )

        expected_log_minus = (
            log_span - expected_correction
        )

        expected_log_plus = (
            log_span - z - expected_correction
        )

        positive_branch_ok = (
            positive_branch_ok
            and math.isclose(
                log_minus,
                expected_log_minus,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            and math.isclose(
                log_plus,
                expected_log_plus,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        )

    checks["positive_logistic_branch_formula"] = bool(
        positive_branch_ok
    )

    # ------------------------------------------------------------------------
    # Vérification de l'aller-retour
    # ------------------------------------------------------------------------

    test_radii = (
        parameters.r_minus
        + 0.15 * parameters.horizon_gap,

        parameters.r_minus
        + 0.50 * parameters.horizon_gap,

        parameters.r_minus
        + 0.85 * parameters.horizon_gap,
    )

    roundtrip_errors = []

    for radius in test_radii:

        r_star = parameters.r_star_from_r(
            radius
        )

        inverse = parameters.r_from_r_star_detailed(
            r_star
        )

        roundtrip_errors.append(
            abs(inverse.r - radius)
        )

    max_roundtrip_error = max(
        roundtrip_errors
    )

    checks["roundtrip_accuracy"] = (
        max_roundtrip_error
        <= 1e-9 * max(1.0, parameters.M)
    )

    # ------------------------------------------------------------------------
    # Vérification des branches asymptotiques
    # ------------------------------------------------------------------------

    inner_inverse = parameters.r_from_r_star_detailed(
        30.0
    )

    outer_inverse = parameters.r_from_r_star_detailed(
        -30.0
    )

    checks["positive_rstar_inner_branch"] = (
        inner_inverse.branch == "inner_horizon_asymptotic"
    )

    checks["negative_rstar_outer_branch"] = (
        outer_inverse.branch == "outer_horizon_asymptotic"
    )

    # ------------------------------------------------------------------------
    # Résumé
    # ------------------------------------------------------------------------

    failed = [
        key
        for key, value in checks.items()
        if not value
    ]

    return {
        "module_version": MODULE_VERSION,
        "checks": checks,
        "check_count": len(checks),
        "passed_count": len(checks) - len(failed),
        "failed_count": len(failed),
        "failed_checks": failed,
        "all_passed": len(failed) == 0,
        "max_roundtrip_error": float(
            max_roundtrip_error
        ),
        "scope": (
            "internal numerical consistency checks; "
            "not a physical validation"
        ),
    }


# ============================================================================
# DIAGNOSTICS EN LIGNE DE COMMANDE
# ============================================================================

def _print_diagnostics(
    params: KerrParameters,
    omega: float,
    l: int,
    m: int,
    mu: float,
) -> None:

    diagnostics = radial_diagnostics(
        params,
        omega=omega,
        l=l,
        m=m,
        mu=mu,
    )

    print()
    print("=" * 76)
    print("DIAGNOSTICS ANALYTIQUES KERR")
    print("=" * 76)

    for key, value in diagnostics.items():

        if isinstance(value, float):
            print(
                f"{key:<34} : {value:.12g}"
            )

        else:
            print(
                f"{key:<34} : {value}"
            )

    print("=" * 76)


def _print_inverse_tests(
    params: KerrParameters,
    targets: Tuple[float, ...],
) -> None:

    print()
    print("=" * 76)
    print("INVERSION DE LA COORDONNÉE TORTUE")
    print("=" * 76)

    for target in targets:

        inverse = params.r_from_r_star_detailed(
            target
        )

        print(
            f"r*={target:+.8g} | "
            f"r={inverse.r:.17g} | "
            f"branche={inverse.branch} | "
            f"résidu={inverse.residual:+.6e} | "
            f"z={inverse.z:+.8g}"
        )

        print(
            f"    eps_-={inverse.eps_minus:.8e} | "
            f"eps_+={inverse.eps_plus:.8e}"
        )

        print(
            f"    log(eps_-)={inverse.log_eps_minus:+.8g} | "
            f"log(eps_+)={inverse.log_eps_plus:+.8g}"
        )

        print(
            f"    représentable={inverse.representable_interior} | "
            f"itérations={inverse.iterations} | "
            f"appels={inverse.function_calls}"
        )

    print("=" * 76)


# ============================================================================
# MAIN
# ============================================================================

def main() -> int:
    """
    Exécute les diagnostics analytiques intégrés.

    Codes de retour :
        0 : diagnostics internes réussis.
        1 : au moins un contrôle interne échoué.
        2 : erreur de configuration ou d'exécution.
    """

    try:

        print(
            f"Module Kerr radial — version {MODULE_VERSION}"
        )

        print(
            "Convention : chi=a/M"
        )

        print(
            "Domaine inter-horizons : 0<a<M"
        )

        print()

        spins = (
            0.500,
            0.900,
            0.990,
            0.999,
        )

        for spin in spins:

            params = KerrParameters(
                M=1.0,
                a=spin,
            )

            diagnostics = radial_diagnostics(
                params,
                omega=0.8,
                l=1,
                m=1,
            )

            print(
                f"a/M={spin:.3f} | "
                f"r_-={params.r_minus:.10f} | "
                f"r_+={params.r_plus:.10f} | "
                f"kappa_-={params.kappa_minus:.8e} | "
                f"Omega_H^-={params.omega_H_minus:.10f} | "
                f"k_-={diagnostics['k_minus']:+.8e}"
            )

        # --------------------------------------------------------------------
        # Exemple détaillé avec a/M=0.9
        # --------------------------------------------------------------------

        reference = KerrParameters(
            M=1.0,
            a=0.9,
        )

        _print_diagnostics(
            reference,
            omega=0.8,
            l=1,
            m=1,
            mu=0.0,
        )

        _print_inverse_tests(
            reference,
            targets=(
                -30.0,
                0.0,
                30.0,
            ),
        )

        # --------------------------------------------------------------------
        # Auto-vérifications
        # --------------------------------------------------------------------

        print()
        print("=" * 76)
        print("AUTO-VÉRIFICATIONS INTERNES")
        print("=" * 76)

        report = _self_check()

        for name, passed in report["checks"].items():

            status = (
                "OK"
                if passed
                else "ÉCHEC"
            )

            print(
                f"{status:<8} {name}"
            )

        print()
        print(
            f"Réussis : {report['passed_count']}/"
            f"{report['check_count']}"
        )

        print(
            f"Échecs  : {report['failed_count']}"
        )

        print("=" * 76)

        if not report["all_passed"]:
            return 1

        return 0

    except Exception as exc:

        print(
            f"ERREUR : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 2


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
