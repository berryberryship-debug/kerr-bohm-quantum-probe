
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
integrate_modes.py
==================

Version : 2.1.0

Intégration numérique de l'équation radiale de Carter dans la région
inter-horizons d'un trou noir de Kerr.

Fonctionnalités
---------------
1. Inversion de r*(r) par variable logarithmique monotone.
2. Conservation explicite des distances aux deux horizons.
3. Intégration complexe de l'équation radiale par DOP853.
4. Extraction des coefficients asymptotiques par projection de
   Wronskien lorsque k_- est suffisamment éloigné de zéro.
5. Bascule vers une représentation affine locale lorsque k_- -> 0.
6. Contrôle relatif ET absolu de la conservation du Wronskien.
7. Calcul du facteur conforme bohmien Omega² et de Q/m².
8. Détection des changements de signe sans franchir les lacunes
   de données non finies.
9. Localisation du premier zéro détectable.
10. Ajustement log-log exploratoire de la divergence près de r_-.
11. Calcul d'un temps propre effectif intégré.
12. Diagnostics numériques, validation des entrées et exports JSON.

Limites physiques à conserver
-----------------------------
- Le potentiel radial est celui du modèle fourni initialement.
- Sa validation physique dépend de l'équation radiale de départ,
  de la séparation de Carter et de la transformation R -> psi.
- Le facteur conforme calculé est une construction du modèle.
- Le rapport |A_out/A_in| est un rapport d'amplitudes, pas un
  coefficient de flux ou de probabilité.
- La base affine lorsque k_- est proche de zéro ne définit pas
  deux amplitudes de diffusion indépendantes.
- Les offsets logarithmiques sont conservés lors de l'inversion.
  Les opérations ultérieures en float64 restent soumises aux limites
  de représentation numérique.

Domaine
-------
Cette implémentation inter-horizons exige :

    M > 0
    0 < a < M

Le cas a=0 est exclu de ce protocole.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from kerr_radial import (
    KerrParameters,
    carter_separation_constant,
    effective_schrodinger_potential,
)


# ============================================================================
# VERSION ET CONSTANTES NUMÉRIQUES
# ============================================================================

MODULE_VERSION = "2.1.0"
RESULT_SCHEMA_VERSION = "2.1"

K_MINUS_AFFINE_THRESHOLD: float = 1e-6

DEFAULT_RTOL: float = 1e-11
DEFAULT_ATOL: float = 1e-13

DEFAULT_WRONSKIAN_TOLERANCE: float = 1e-6
DEFAULT_AMPLITUDE_FLOOR: float = 1e-30

FLOAT_EPSILON = float(np.finfo(np.float64).eps)
FLOAT_TINY = float(np.finfo(np.float64).tiny)
FLOAT_MAX = float(np.finfo(np.float64).max)


# ============================================================================
# VALIDATION DES ENTRÉES
# ============================================================================

def _finite_float(value: Any, name: str) -> float:
    """
    Convertit une valeur en float et refuse NaN et infini.

    Les booléens sont refusés explicitement : bool est une sous-classe
    de int en Python, mais ne constitue pas ici une entrée numérique
    pertinente.
    """
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} doit être un nombre réel, pas un booléen.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} doit être numérique.") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def _validate_integer(
    value: Any,
    name: str,
    minimum: Optional[int] = None,
) -> int:
    """Valide un entier sans conversion silencieuse d'un réel."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} doit être un entier.")

    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} doit être un entier.")

    result = int(value)

    if minimum is not None and result < minimum:
        raise ValueError(f"{name} doit être >= {minimum}.")

    return result


def _validate_mode_numbers(l: int, m: int) -> Tuple[int, int]:
    """Vérifie les contraintes sur les nombres quantiques."""
    l = _validate_integer(l, "l", minimum=0)
    m = _validate_integer(m, "m")

    if abs(m) > l:
        raise ValueError(
            "Les nombres quantiques doivent satisfaire |m| <= l "
            f"(l={l}, m={m})."
        )

    return l, m


def _validate_positive_float(value: Any, name: str) -> float:
    result = _finite_float(value, name)

    if result <= 0.0:
        raise ValueError(f"{name} doit être strictement positif.")

    return result


def _validate_nonnegative_float(value: Any, name: str) -> float:
    result = _finite_float(value, name)

    if result < 0.0:
        raise ValueError(f"{name} doit être positif ou nul.")

    return result


def _validate_kerr_inter_horizon(params: KerrParameters) -> None:
    """
    Vérifie le domaine géométrique utilisé par le solveur.

    Le spin nul ne possède pas l'horizon interne de Kerr non dégénéré
    requis par le protocole.
    """
    if not isinstance(params, KerrParameters):
        raise TypeError(
            "params doit être une instance de KerrParameters."
        )

    M = _finite_float(params.M, "M")
    a = _finite_float(params.a, "a")

    if M <= 0.0:
        raise ValueError("M doit être strictement positif.")

    if not (0.0 < a < M):
        raise ValueError(
            "L'intégration inter-horizons exige 0 < a < M. "
            "Le cas a=0 est exclu de ce protocole."
        )

    gap = _finite_float(params.horizon_gap, "horizon_gap")

    if gap <= 0.0:
        raise ValueError(
            "L'écart entre les horizons doit être strictement positif."
        )


def _validate_profile(
    values: Any,
    name: str,
    expected_length: Optional[int] = None,
) -> np.ndarray:
    """Convertit un profil en tableau float64 unidimensionnel."""
    array = np.asarray(values, dtype=np.float64)

    if array.ndim != 1:
        raise ValueError(f"{name} doit être un tableau unidimensionnel.")

    if expected_length is not None and len(array) != expected_length:
        raise ValueError(
            f"{name} possède {len(array)} éléments ; "
            f"{expected_length} étaient attendus."
        )

    return array


# ============================================================================
# INVERSION LOGARITHMIQUE DE r*
# ============================================================================

def _invert_r_star_offsets(
    params: KerrParameters,
    r_star: float,
) -> Tuple[float, float, float]:
    """
    Inverse r* et retourne :

        (r, eps_minus, eps_plus)

    L'inversion est effectuée par la variable logarithmique monotone
    implémentée dans KerrParameters.

    Aucune branche n'est choisie à partir du signe de r*.

    Limite de représentation :
    --------------------------
    Les distances peuvent être arrondies à zéro si elles sont plus
    petites que le plus petit nombre représentable en float64.

    Les logarithmes des offsets restent accessibles dans le résultat
    détaillé fourni par KerrParameters.
    """
    _validate_kerr_inter_horizon(params)
    r_star = _finite_float(r_star, "r_star")

    inverse = params.r_from_r_star_detailed(r_star)

    if not bool(inverse.converged):
        raise RuntimeError(
            "L'inversion de r* n'a pas convergé : "
            f"r*={r_star}, résidu={inverse.residual}."
        )

    r_value = _finite_float(inverse.r, "r inverse")
    eps_minus = _finite_float(
        inverse.eps_minus,
        "eps_minus",
    )
    eps_plus = _finite_float(
        inverse.eps_plus,
        "eps_plus",
    )

    if eps_minus < 0.0 or eps_plus < 0.0:
        raise ArithmeticError(
            "Une distance d'horizon est négative."
        )

    if not (np.isfinite(inverse.residual)):
        raise FloatingPointError(
            "Le résidu de l'inversion n'est pas fini."
        )

    return (
        float(r_value),
        float(eps_minus),
        float(eps_plus),
    )


# ============================================================================
# POTENTIEL RADIAL
# ============================================================================

def _potential_from_offsets(
    r: float,
    eps_minus: float,
    eps_plus: float,
    params: KerrParameters,
    omega: float,
    l: int,
    m: int,
    mu: float,
) -> float:
    """
    Évalue le potentiel effectif W(r).

    La quantité Delta est calculée sous la forme :

        Delta = -eps_plus * eps_minus

    Cette forme évite la soustraction de deux rayons presque égaux
    aux horizons.

    La structure du potentiel initial est conservée :

        W = U_kin - V_geom

        U_kin =
            [H_r² - Delta(mu² r² + lambda)] / (r²+a²)²

        H_r = (r²+a²) omega - a m

        V_geom =
            Delta [
                (2 M r - 2 a²)(r²+a²) + 3 a² Delta
            ] / (r²+a²)^4
    """
    r = _finite_float(r, "r")
    eps_minus = _finite_float(eps_minus, "eps_minus")
    eps_plus = _finite_float(eps_plus, "eps_plus")
    omega = _finite_float(omega, "omega")
    mu = _validate_nonnegative_float(mu, "mu")

    l, m = _validate_mode_numbers(l, m)

    if eps_minus < 0.0 or eps_plus < 0.0:
        raise ValueError(
            "Les offsets d'horizon doivent être positifs ou nuls."
        )

    if not isinstance(params, KerrParameters):
        raise TypeError("params doit être une instance de KerrParameters.")

    a = float(params.a)
    M = float(params.M)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        delta = -eps_plus * eps_minus
        r2_a2 = r * r + a * a

        if not np.isfinite(r2_a2) or r2_a2 <= 0.0:
            raise FloatingPointError(
                "La quantité r²+a² n'est pas représentable."
            )

        lam = float(
            carter_separation_constant(
                l=l,
                m=m,
                a=a,
                omega=omega,
                mu=mu,
            )
        )

        H_r = r2_a2 * omega - a * m

        U_kin = (
            H_r**2
            - delta * (mu**2 * r**2 + lam)
        ) / (r2_a2**2)

        V_geom = (
            delta
            * (
                (2.0 * M * r - 2.0 * a**2) * r2_a2
                + 3.0 * a**2 * delta
            )
            / (r2_a2**4)
        )

        result = U_kin - V_geom

    if not np.isfinite(result):
        raise FloatingPointError(
            "Potentiel radial non fini : "
            f"r={r}, eps_minus={eps_minus}, "
            f"eps_plus={eps_plus}."
        )

    return float(result)


# ============================================================================
# STRUCTURE DE RÉSULTATS
# ============================================================================

@dataclass
class ScatteringResult:
    """
    Résultats complets de l'intégration radiale.

    A_in et A_out :
        amplitudes de diffusion lorsque asymptotic_basis='plane_wave'.

    En régime affine :
        A_in et A_out conservent les coefficients locaux historiques
        pour compatibilité d'interface. Ils ne sont pas des amplitudes
        de diffusion.

    Wronskien :
        wronskian_drift représente la dérive relative lorsque le flux
        initial est suffisamment grand.

        wronskian_absolute_drift fournit toujours la dérive absolue.
    """

    params: KerrParameters
    omega: float
    l: int
    m: int
    mu: float

    k_plus: float
    k_minus: float

    A_in: complex
    A_out: complex
    reflection_ratio: float

    r_star_grid: np.ndarray
    r_grid: np.ndarray
    psi: np.ndarray
    dpsi_drstar: np.ndarray

    eps_minus_grid: Optional[np.ndarray] = None
    eps_plus_grid: Optional[np.ndarray] = None
    W_potential: Optional[np.ndarray] = None

    wronskian_drift: float = float("nan")
    asymptotic_basis: str = "plane_wave"

    solver_success: bool = True
    solver_message: str = ""
    solver_nfev: int = 0

    projection_status: str = "not_evaluated"
    amplitude_in_abs: float = float("nan")
    amplitude_out_abs: float = float("nan")

    inversion_residual_max: float = float("nan")
    finite_potential_fraction: float = float("nan")

    wronskian_absolute_drift: float = float("nan")
    wronskian_initial: float = float("nan")
    wronskian_final: float = float("nan")
    wronskian_relative_defined: bool = False

    @property
    def is_high_quality(self) -> bool:
        """
        Indicateur logiciel conservateur.

        Si le flux initial est presque nul, la dérive relative n'est
        pas définie de manière fiable. Dans ce cas, cet indicateur
        retourne False plutôt que de produire une validation artificielle.
        """
        return bool(
            self.solver_success
            and self.wronskian_relative_defined
            and np.isfinite(self.wronskian_drift)
            and self.wronskian_drift < DEFAULT_WRONSKIAN_TOLERANCE
        )

    @property
    def has_plane_wave_projection(self) -> bool:
        return self.asymptotic_basis == "plane_wave"

    @property
    def has_affine_projection(self) -> bool:
        return self.asymptotic_basis == "affine"

    def summary(self) -> str:
        """Résumé textuel destiné aux audits et journaux."""
        if self.has_plane_wave_projection:
            ratio_str = (
                f"{self.reflection_ratio:.8g}"
                if np.isfinite(self.reflection_ratio)
                else "N/A"
            )
            basis_note = "projection plane"
        else:
            ratio_str = "N/A"
            basis_note = "base affine locale"

        drift_rel = (
            f"{self.wronskian_drift:.3e}"
            if np.isfinite(self.wronskian_drift)
            else "N/A"
        )

        drift_abs = (
            f"{self.wronskian_absolute_drift:.3e}"
            if np.isfinite(self.wronskian_absolute_drift)
            else "N/A"
        )

        return (
            f"a/M={self.params.a/self.params.M:.6f} | "
            f"omega={self.omega:.9g} | "
            f"k_+={self.k_plus:+.6e} | "
            f"k_-={self.k_minus:+.6e} | "
            f"|A_out/A_in|={ratio_str} | "
            f"base={basis_note} | "
            f"dérive W relative={drift_rel} | "
            f"dérive W absolue={drift_abs} | "
            f"nfev={self.solver_nfev}"
        )


# ============================================================================
# INTÉGRATION RADIALE
# ============================================================================

def integrate_carter_radial(
    params: KerrParameters,
    omega: float = 0.8,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
    r_star_min: float = -35.0,
    r_star_max: float = 35.0,
    num_points: int = 4000,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> ScatteringResult:
    """
    Intègre :

        d²psi/dr*² + W(r(r*)) psi = 0

    avec DOP853.

    Condition initiale :

        psi(r*_min)  = exp(-i k_+ r*_min)
        psi'(r*_min) = -i k_+ psi(r*_min)

    La convention temporelle correspondante doit être conservée
    lors de toute comparaison avec une autre convention de Fourier.

    Les valeurs de r* sont ordonnées de r_star_min vers r_star_max.
    Dans le domaine inter-horizons retenu, cette progression conduit
    de la proximité de r_+ vers la proximité de r_-.
    """
    _validate_kerr_inter_horizon(params)

    omega = _finite_float(omega, "omega")
    mu = _validate_nonnegative_float(mu, "mu")

    r_star_min = _finite_float(r_star_min, "r_star_min")
    r_star_max = _finite_float(r_star_max, "r_star_max")

    rtol = _validate_positive_float(rtol, "rtol")
    atol = _validate_positive_float(atol, "atol")

    l, m = _validate_mode_numbers(l, m)

    num_points = _validate_integer(
        num_points,
        "num_points",
        minimum=20,
    )

    if r_star_min >= r_star_max:
        raise ValueError(
            "r_star_min doit être strictement inférieur à r_star_max."
        )

    # ------------------------------------------------------------------
    # Nombres d'onde aux horizons.
    # ------------------------------------------------------------------

    k_plus = float(
        omega - m * params.omega_H_plus
    )

    k_minus = float(
        omega - m * params.omega_H_minus
    )

    if not np.isfinite(k_plus) or not np.isfinite(k_minus):
        raise FloatingPointError(
            "Les nombres d'onde aux horizons ne sont pas finis."
        )

    # ------------------------------------------------------------------
    # Condition initiale.
    # ------------------------------------------------------------------

    phase_init = -k_plus * r_star_min

    if not np.isfinite(phase_init):
        raise FloatingPointError(
            "La phase initiale n'est pas représentable."
        )

    psi0 = np.exp(1j * phase_init)
    dpsi0 = -1j * k_plus * psi0

    y0 = np.asarray(
        [
            psi0.real,
            psi0.imag,
            dpsi0.real,
            dpsi0.imag,
        ],
        dtype=np.float64,
    )

    if not np.all(np.isfinite(y0)):
        raise FloatingPointError(
            "La condition initiale contient des valeurs non finies."
        )

    # ------------------------------------------------------------------
    # Inversion de r* avec cache.
    # ------------------------------------------------------------------

    inversion_cache: Dict[
        float,
        Tuple[float, float, float],
    ] = {}

    def get_offsets(
        r_star_value: float,
    ) -> Tuple[float, float, float]:
        key = float(r_star_value)

        cached = inversion_cache.get(key)

        if cached is None:
            cached = _invert_r_star_offsets(
                params,
                key,
            )
            inversion_cache[key] = cached

        return cached

    # ------------------------------------------------------------------
    # Équation différentielle réelle équivalente.
    # ------------------------------------------------------------------

    def rhs(
        r_star_value: float,
        y_vec: np.ndarray,
    ) -> np.ndarray:
        if not np.all(np.isfinite(y_vec)):
            raise FloatingPointError(
                "Le vecteur d'état contient des valeurs non finies."
            )

        r_val, eps_minus, eps_plus = get_offsets(
            float(r_star_value)
        )

        W_val = _potential_from_offsets(
            r=r_val,
            eps_minus=eps_minus,
            eps_plus=eps_plus,
            params=params,
            omega=omega,
            l=l,
            m=m,
            mu=mu,
        )

        derivative = np.asarray(
            [
                y_vec[2],
                y_vec[3],
                -W_val * y_vec[0],
                -W_val * y_vec[1],
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(derivative)):
            raise FloatingPointError(
                f"Dérivée non finie au point r*={r_star_value}."
            )

        return derivative

    r_star_eval = np.linspace(
        r_star_min,
        r_star_max,
        num_points,
        dtype=np.float64,
    )

    if not np.all(np.diff(r_star_eval) > 0.0):
        raise RuntimeError(
            "La grille r* n'est pas strictement croissante."
        )

    # ------------------------------------------------------------------
    # Solveur DOP853.
    # ------------------------------------------------------------------

    sol = solve_ivp(
        fun=rhs,
        t_span=(r_star_min, r_star_max),
        y0=y0,
        t_eval=r_star_eval,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )

    if not sol.success:
        raise RuntimeError(
            "Échec de l'intégration radiale DOP853 : "
            f"{sol.message}"
        )

    if sol.y.ndim != 2:
        raise RuntimeError(
            "Le solveur a retourné un tableau d'état de dimension inattendue."
        )

    if sol.y.shape != (4, num_points):
        raise RuntimeError(
            "Dimension de sortie incorrecte : "
            f"{sol.y.shape}, attendu (4, {num_points})."
        )

    if len(sol.t) != num_points:
        raise RuntimeError(
            "Nombre de points retournés incorrect : "
            f"{len(sol.t)} au lieu de {num_points}."
        )

    if not np.all(np.isfinite(sol.y)):
        raise FloatingPointError(
            "Le solveur a produit des valeurs non finies."
        )

    if not np.all(np.isfinite(sol.t)):
        raise FloatingPointError(
            "La grille de sortie contient des valeurs non finies."
        )

    # ------------------------------------------------------------------
    # Reconstruction des fonctions complexes.
    # ------------------------------------------------------------------

    psi_arr = (
        sol.y[0]
        + 1j * sol.y[1]
    )

    dpsi_arr = (
        sol.y[2]
        + 1j * sol.y[3]
    )

    if not (
        np.all(np.isfinite(psi_arr.real))
        and np.all(np.isfinite(psi_arr.imag))
        and np.all(np.isfinite(dpsi_arr.real))
        and np.all(np.isfinite(dpsi_arr.imag))
    ):
        raise FloatingPointError(
            "La reconstruction complexe contient des valeurs non finies."
        )

    # ------------------------------------------------------------------
    # Reconstruction des offsets.
    # ------------------------------------------------------------------

    inversions = [
        get_offsets(float(rs))
        for rs in sol.t
    ]

    r_arr = np.asarray(
        [item[0] for item in inversions],
        dtype=np.float64,
    )

    eps_minus_arr = np.asarray(
        [item[1] for item in inversions],
        dtype=np.float64,
    )

    eps_plus_arr = np.asarray(
        [item[2] for item in inversions],
        dtype=np.float64,
    )

    if not (
        np.all(np.isfinite(r_arr))
        and np.all(np.isfinite(eps_minus_arr))
        and np.all(np.isfinite(eps_plus_arr))
    ):
        raise FloatingPointError(
            "Les profils géométriques reconstruits ne sont pas finis."
        )

    if np.any(eps_minus_arr < 0.0):
        raise ArithmeticError(
            "Des offsets eps_minus négatifs ont été détectés."
        )

    if np.any(eps_plus_arr < 0.0):
        raise ArithmeticError(
            "Des offsets eps_plus négatifs ont été détectés."
        )

    if not np.all(np.diff(r_arr) < 0.0):
        raise ArithmeticError(
            "Le rayon r ne décroît pas strictement avec la grille r*. "
            "Vérifier la convention de tortue et l'inversion."
        )

    # ------------------------------------------------------------------
    # Résidus d'inversion.
    # ------------------------------------------------------------------

    inverse_details = [
        params.r_from_r_star_detailed(float(rs))
        for rs in sol.t
    ]

    residuals = np.asarray(
        [abs(float(item.residual)) for item in inverse_details],
        dtype=np.float64,
    )

    if not np.all(np.isfinite(residuals)):
        raise FloatingPointError(
            "Les résidus d'inversion contiennent des valeurs non finies."
        )

    inversion_residual_max = float(
        np.max(residuals)
    )

    # ------------------------------------------------------------------
    # Potentiel radial sur la grille.
    # ------------------------------------------------------------------

    W_arr = np.asarray(
        [
            _potential_from_offsets(
                r=rv,
                eps_minus=em,
                eps_plus=ep,
                params=params,
                omega=omega,
                l=l,
                m=m,
                mu=mu,
            )
            for rv, em, ep in zip(
                r_arr,
                eps_minus_arr,
                eps_plus_arr,
            )
        ],
        dtype=np.float64,
    )

    finite_potential_fraction = float(
        np.mean(np.isfinite(W_arr))
    )

    if finite_potential_fraction != 1.0:
        raise FloatingPointError(
            "Le potentiel radial contient des valeurs non finies."
        )

    # ------------------------------------------------------------------
    # Wronskien.
    #
    # Pour une équation réelle :
    #
    # W = Im(conj(psi) * dpsi/dr*)
    #
    # est constant.
    #
    # La dérive relative n'est pas pertinente lorsque le flux initial
    # est nul ou trop proche de zéro. La dérive absolue reste disponible.
    # ------------------------------------------------------------------

    wronskian_series = np.imag(
        np.conj(psi_arr) * dpsi_arr
    )

    if not np.all(np.isfinite(wronskian_series)):
        raise FloatingPointError(
            "Le Wronskien contient des valeurs non finies."
        )

    w_init = float(wronskian_series[0])
    w_final = float(wronskian_series[-1])

    wronskian_absolute_drift = float(
        np.max(
            np.abs(wronskian_series - w_init)
        )
    )

    wronskian_scale = float(
        max(
            np.max(np.abs(wronskian_series)),
            abs(w_init),
            abs(w_final),
        )
    )

    # Seuil de définition du rapport relatif.
    relative_floor = (
        100.0
        * FLOAT_EPSILON
        * max(1.0, float(np.max(np.abs(psi_arr))) *
              float(np.max(np.abs(dpsi_arr))))
    )

    wronskian_relative_defined = bool(
        abs(w_init) > relative_floor
    )

    if wronskian_relative_defined:
        wronskian_drift = float(
            wronskian_absolute_drift / abs(w_init)
        )
    else:
        wronskian_drift = float("nan")

    if not np.isfinite(wronskian_absolute_drift):
        raise FloatingPointError(
            "La dérive absolue du Wronskien n'est pas finie."
        )

    # ------------------------------------------------------------------
    # Projection asymptotique près de l'horizon interne.
    # ------------------------------------------------------------------

    rs_end = float(sol.t[-1])
    psi_end = complex(psi_arr[-1])
    dpsi_end = complex(dpsi_arr[-1])

    if abs(k_minus) >= K_MINUS_AFFINE_THRESHOLD:

        # Décomposition :
        #
        # psi = A_in exp(-i k_- r*)
        #     + A_out exp(+i k_- r*)
        #
        # A_in =
        #  1/2 (psi + i psi'/k_-) exp(+i k_- r*)
        #
        # A_out =
        #  1/2 (psi - i psi'/k_-) exp(-i k_- r*)

        with np.errstate(
            divide="ignore",
            invalid="ignore",
            over="ignore",
        ):
            A_in = (
                0.5
                * (
                    psi_end
                    + 1j * dpsi_end / k_minus
                )
                * np.exp(1j * k_minus * rs_end)
            )

            A_out = (
                0.5
                * (
                    psi_end
                    - 1j * dpsi_end / k_minus
                )
                * np.exp(-1j * k_minus * rs_end)
            )

        if not (
            np.isfinite(A_in.real)
            and np.isfinite(A_in.imag)
            and np.isfinite(A_out.real)
            and np.isfinite(A_out.imag)
        ):
            raise FloatingPointError(
                "La projection en ondes planes a produit "
                "des coefficients non finis."
            )

        amplitude_in_abs = float(abs(A_in))
        amplitude_out_abs = float(abs(A_out))

        if amplitude_in_abs > DEFAULT_AMPLITUDE_FLOOR:
            reflection_ratio = float(
                amplitude_out_abs / amplitude_in_abs
            )

            if np.isfinite(reflection_ratio):
                projection_status = "plane_wave_projection"
            else:
                reflection_ratio = float("nan")
                projection_status = "non_finite_reflection_ratio"

        else:
            reflection_ratio = float("nan")
            projection_status = "incident_amplitude_below_floor"

        asymptotic_basis = "plane_wave"

    else:

        # Régime critique :
        #
        # psi(r*) ~ C0 + C1 r*
        #
        # C1 = psi'
        # C0 = psi - r* psi'
        #
        # Ces coefficients sont locaux et affines.
        # Ils ne sont pas des amplitudes de diffusion.

        C1 = dpsi_end
        C0 = psi_end - C1 * rs_end

        A_in = complex(C0)
        A_out = complex(C1)

        amplitude_in_abs = float(abs(C0))
        amplitude_out_abs = float(abs(C1))

        reflection_ratio = float("nan")
        asymptotic_basis = "affine"
        projection_status = "local_affine_coefficients_only"

    # ------------------------------------------------------------------
    # Construction du résultat.
    # ------------------------------------------------------------------

    return ScatteringResult(
        params=params,
        omega=float(omega),
        l=int(l),
        m=int(m),
        mu=float(mu),

        k_plus=float(k_plus),
        k_minus=float(k_minus),

        A_in=complex(A_in),
        A_out=complex(A_out),
        reflection_ratio=float(reflection_ratio),

        r_star_grid=np.asarray(sol.t, dtype=np.float64),
        r_grid=r_arr,
        psi=np.asarray(psi_arr, dtype=np.complex128),
        dpsi_drstar=np.asarray(dpsi_arr, dtype=np.complex128),

        eps_minus_grid=eps_minus_arr,
        eps_plus_grid=eps_plus_arr,
        W_potential=W_arr,

        wronskian_drift=float(wronskian_drift),
        asymptotic_basis=asymptotic_basis,

        solver_success=bool(sol.success),
        solver_message=str(sol.message),
        solver_nfev=int(sol.nfev),

        projection_status=projection_status,
        amplitude_in_abs=float(amplitude_in_abs),
        amplitude_out_abs=float(amplitude_out_abs),

        inversion_residual_max=float(inversion_residual_max),
        finite_potential_fraction=float(finite_potential_fraction),

        wronskian_absolute_drift=float(
            wronskian_absolute_drift
        ),
        wronskian_initial=float(w_init),
        wronskian_final=float(w_final),
        wronskian_relative_defined=wronskian_relative_defined,
    )


# ============================================================================
# FACTEUR CONFORME ET POTENTIEL QUANTIQUE
# ============================================================================

def compute_conformal_factor_profile(
    res: ScatteringResult,
    theta: float = np.pi / 4.0,
    hbar_over_m: float = 1.0,
    include_angular_term: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcule les profils :

        Q/m²
        Omega² = 1 + Q/m²

    Transformation conservée :

        R_amp = |psi| / sqrt(r²+a²)

    Le terme radial utilise :

        Box(R_amp)/R_amp

    Les points où l'amplitude est trop faible, où Delta est nul
    ou où une opération devient non représentable sont retournés
    sous forme de NaN.

    Aucun plancher artificiel n'est appliqué à l'amplitude pour
    fabriquer une valeur finie au voisinage d'un nœud.

    Limite :
        La signification physique de cette construction dépend de
        la définition du champ, de la métrique et de l'opérateur
        conforme retenus dans le modèle.
    """
    if not isinstance(res, ScatteringResult):
        raise TypeError(
            "res doit être une instance de ScatteringResult."
        )

    theta = _finite_float(theta, "theta")
    hbar_over_m = _validate_nonnegative_float(
        hbar_over_m,
        "hbar_over_m",
    )

    if not (0.0 <= theta <= np.pi):
        raise ValueError(
            "theta doit appartenir à [0, pi]."
        )

    if not isinstance(include_angular_term, (bool, np.bool_)):
        raise TypeError(
            "include_angular_term doit être booléen."
        )

    p = res.params

    r = _validate_profile(
        res.r_grid,
        "r_grid",
    )

    psi = np.asarray(
        res.psi,
        dtype=np.complex128,
    )

    dpsi = np.asarray(
        res.dpsi_drstar,
        dtype=np.complex128,
    )

    if psi.ndim != 1 or dpsi.ndim != 1:
        raise ValueError(
            "psi et dpsi_drstar doivent être unidimensionnels."
        )

    if not (
        len(r) == len(psi) == len(dpsi)
    ):
        raise ValueError(
            "Les profils radiaux doivent avoir la même longueur."
        )

    if len(r) < 3:
        raise ValueError(
            "Au moins trois points radiaux sont nécessaires."
        )

    if not (
        np.all(np.isfinite(r))
        and np.all(np.isfinite(psi.real))
        and np.all(np.isfinite(psi.imag))
        and np.all(np.isfinite(dpsi.real))
        and np.all(np.isfinite(dpsi.imag))
    ):
        raise FloatingPointError(
            "Les profils d'entrée contiennent des valeurs non finies."
        )

    a = float(p.a)
    M = float(p.M)

    # ------------------------------------------------------------------
    # Delta.
    # ------------------------------------------------------------------

    if (
        res.eps_minus_grid is not None
        and res.eps_plus_grid is not None
    ):
        eps_minus = _validate_profile(
            res.eps_minus_grid,
            "eps_minus_grid",
            expected_length=len(r),
        )

        eps_plus = _validate_profile(
            res.eps_plus_grid,
            "eps_plus_grid",
            expected_length=len(r),
        )

        if np.any(eps_minus < 0.0) or np.any(eps_plus < 0.0):
            raise ArithmeticError(
                "Des offsets négatifs sont présents."
            )

        with np.errstate(over="ignore", invalid="ignore"):
            delta = -eps_minus * eps_plus

    else:
        with np.errstate(over="ignore", invalid="ignore"):
            delta = (
                (r - p.r_plus)
                * (r - p.r_minus)
            )

    if not np.all(np.isfinite(delta)):
        raise FloatingPointError(
            "Delta contient des valeurs non représentables."
        )

    # ------------------------------------------------------------------
    # Potentiel W.
    # ------------------------------------------------------------------

    if res.W_potential is not None:
        W_arr = _validate_profile(
            res.W_potential,
            "W_potential",
            expected_length=len(r),
        )
    else:
        W_arr = np.asarray(
            [
                effective_schrodinger_potential(
                    float(rv),
                    p,
                    omega=res.omega,
                    l=res.l,
                    m=res.m,
                    mu=res.mu,
                )
                for rv in r
            ],
            dtype=np.float64,
        )

    if not np.all(np.isfinite(W_arr)):
        raise FloatingPointError(
            "W_potential contient des valeurs non finies."
        )

    # ------------------------------------------------------------------
    # Amplitude de psi et dérivées.
    # ------------------------------------------------------------------

    amplitude = np.abs(psi)

    amplitude_valid = (
        np.isfinite(amplitude)
        & (amplitude > DEFAULT_AMPLITUDE_FLOOR)
    )

    A_amp = np.full(
        len(r),
        np.nan,
        dtype=np.float64,
    )

    A_amp[amplitude_valid] = amplitude[amplitude_valid]

    d2psi = -W_arr * psi

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        dA_drstar = (
            np.real(np.conj(psi) * dpsi)
            / A_amp
        )

        d2A_drstar2 = (
            np.abs(dpsi)**2
            + np.real(np.conj(psi) * d2psi)
            - dA_drstar**2
        ) / A_amp

    # ------------------------------------------------------------------
    # Transformation r <-> r*.
    #
    # dr/dr* = Delta/(r²+a²)
    #
    # d²r/dr*² =
    # Delta [(2r-2M)(r²+a²)-2r Delta] / (r²+a²)^3
    # ------------------------------------------------------------------

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        r2_a2 = r**2 + a**2

        dr_drstar = delta / r2_a2

        d2r_drstar2 = (
            delta
            * (
                (2.0 * r - 2.0 * M) * r2_a2
                - 2.0 * r * delta
            )
            / (r2_a2**3)
        )

    # ------------------------------------------------------------------
    # Transformation de l'amplitude radiale.
    #
    # f(r) = (r²+a²)^(-1/2)
    # R_amp = A_amp * f
    # ------------------------------------------------------------------

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        f = r2_a2**(-0.5)

        df_dr = (
            -r * r2_a2**(-1.5)
        )

        d2f_dr2 = (
            (2.0 * r**2 - a**2)
            * r2_a2**(-2.5)
        )

        df_drstar = (
            df_dr * dr_drstar
        )

        d2f_drstar2 = (
            d2f_dr2 * dr_drstar**2
            + df_dr * d2r_drstar2
        )

        R_amp = A_amp * f

        dR_drstar = (
            dA_drstar * f
            + A_amp * df_drstar
        )

        d2R_drstar2 = (
            d2A_drstar2 * f
            + 2.0 * dA_drstar * df_drstar
            + A_amp * d2f_drstar2
        )

    # ------------------------------------------------------------------
    # Opérateur radial.
    #
    # d/dr (Delta dR/dr)
    #
    # = (r²+a²)²/Delta * d²R/dr*²
    #   + 2r*dR/dr*
    #
    # La formule devient singulière lorsque Delta tend vers zéro.
    # Cette singularité est conservée et signalée par NaN/inf.
    # ------------------------------------------------------------------

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        sigma = (
            r**2
            + a**2 * np.cos(theta)**2
        )

        d_delta_dR = (
            (r2_a2**2 / delta)
            * d2R_drstar2
            + 2.0 * r * dR_drstar
        )

        box_R_over_R = (
            d_delta_dR
            / (sigma * R_amp)
        )

    # ------------------------------------------------------------------
    # Terme angulaire facultatif.
    # ------------------------------------------------------------------

    if include_angular_term:
        sin_theta = float(np.sin(theta))

        if abs(sin_theta) < 1e-12:
            raise ValueError(
                "Le terme angulaire exige sin(theta) non nul."
            )

        lam = float(
            carter_separation_constant(
                res.l,
                res.m,
                a,
                res.omega,
                res.mu,
            )
        )

        angular_eig = (
            lam
            + a**2
            * (res.omega**2 - res.mu**2)
            * np.cos(theta)**2
            - res.m**2 / sin_theta**2
        )

        with np.errstate(
            divide="ignore",
            invalid="ignore",
            over="ignore",
        ):
            box_R_over_R = (
                box_R_over_R
                - angular_eig / sigma
            )

    # ------------------------------------------------------------------
    # Potentiel quantique et facteur conforme.
    # ------------------------------------------------------------------

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        Q_over_m2 = (
            -(hbar_over_m**2)
            * box_R_over_R
        )

        omega_sq = (
            1.0 + Q_over_m2
        )

    Q_over_m2 = np.asarray(
        Q_over_m2,
        dtype=np.float64,
    )

    omega_sq = np.asarray(
        omega_sq,
        dtype=np.float64,
    )

    Q_over_m2[~np.isfinite(Q_over_m2)] = np.nan
    omega_sq[~np.isfinite(omega_sq)] = np.nan

    return Q_over_m2, omega_sq


# ============================================================================
# DÉTECTION DES CHANGEMENTS DE SIGNE
# ============================================================================

def count_sign_changes(
    arr: np.ndarray,
    atol: float = 1e-12,
) -> int:
    """
    Compte les changements de signe détectables.

    Convention :
    - les valeurs non finies séparent les segments ;
    - les valeurs de module <= atol sont considérées comme nulles ;
    - les zéros sont ignorés dans le comptage ;
    - un zéro tangent sans changement de signe n'est pas compté ;
    - aucun changement de signe n'est compté à travers une lacune
      de données non finies.

    Cette fonction compte des changements de signe échantillonnés,
    pas le nombre mathématique exact de racines.
    """
    atol = _validate_nonnegative_float(
        atol,
        "atol",
    )

    values = _validate_profile(
        arr,
        "arr",
    )

    total = 0

    finite_mask = np.isfinite(values)

    # Déterminer les segments contigus de valeurs finies.
    indices = np.flatnonzero(finite_mask)

    if indices.size < 2:
        return 0

    segment_start = int(indices[0])
    previous_index = int(indices[0])

    segments = []

    for index_value in indices[1:]:
        index = int(index_value)

        if index != previous_index + 1:
            segments.append(
                (segment_start, previous_index + 1)
            )
            segment_start = index

        previous_index = index

    segments.append(
        (segment_start, previous_index + 1)
    )

    for start, stop in segments:
        segment = values[start:stop]

        if segment.size < 2:
            continue

        signs = np.sign(segment)
        signs[np.abs(segment) <= atol] = 0.0

        nonzero = signs[signs != 0.0]

        if nonzero.size >= 2:
            total += int(
                np.count_nonzero(
                    np.diff(nonzero) != 0.0
                )
            )

    return int(total)


# ============================================================================
# LOCALISATION DU PREMIER ZÉRO
# ============================================================================

def locate_first_zero_offset(
    r_grid: np.ndarray,
    values: np.ndarray,
    r_ref: float,
) -> float:
    """
    Localise par interpolation linéaire le premier zéro détectable.

    Retour :
        r_zero - r_ref

    Retourne NaN lorsqu'aucun zéro n'est détecté.

    Les segments non finis ne sont jamais raccordés artificiellement.

    Limites :
    - un zéro tangent sans changement de signe n'est pas détecté ;
    - l'interpolation linéaire dépend du maillage ;
    - un zéro exactement échantillonné est retourné directement.
    """
    r_ref = _finite_float(
        r_ref,
        "r_ref",
    )

    r = _validate_profile(
        r_grid,
        "r_grid",
    )

    y = _validate_profile(
        values,
        "values",
        expected_length=len(r),
    )

    if len(r) < 2:
        return float("nan")

    if not np.all(np.isfinite(r)):
        raise ValueError(
            "r_grid doit être entièrement fini."
        )

    if np.any(np.diff(r) < 0.0):
        raise ValueError(
            "r_grid doit être monotone croissante."
        )

    # Les zéros exactement échantillonnés sont prioritaires.
    exact_zero_indices = np.flatnonzero(
        np.isfinite(y) & (y == 0.0)
    )

    if exact_zero_indices.size:
        index = int(exact_zero_indices[0])

        return float(
            r[index] - r_ref
        )

    # Rechercher uniquement les paires adjacentes finies.
    valid_pairs = (
        np.isfinite(y[:-1])
        & np.isfinite(y[1:])
    )

    sign_change_indices = np.flatnonzero(
        valid_pairs
        & (
            np.signbit(y[:-1])
            != np.signbit(y[1:])
        )
    )

    if sign_change_indices.size == 0:
        return float("nan")

    index = int(
        sign_change_indices[0]
    )

    r0 = float(r[index])
    r1 = float(r[index + 1])

    y0 = float(y[index])
    y1 = float(y[index + 1])

    denominator = y1 - y0

    if denominator == 0.0:
        return float("nan")

    fraction = -y0 / denominator

    if not np.isfinite(fraction):
        return float("nan")

    fraction = float(
        np.clip(fraction, 0.0, 1.0)
    )

    r_zero = (
        r0
        + fraction * (r1 - r0)
    )

    return float(
        r_zero - r_ref
    )


# ============================================================================
# AJUSTEMENT ASYMPTOTIQUE PRÈS DE L'HORIZON INTERNE
# ============================================================================

def estimate_cauchy_divergence_slope(
    res: ScatteringResult,
    q_over_m2: Optional[np.ndarray] = None,
    tail_fraction: float = 0.2,
    min_points: int = 20,
    q_floor: float = 1e-14,
) -> Dict[str, float]:
    """
    Ajuste :

        log(|Q|/m²) = intercept + slope * log(eps_minus)

    sur la portion terminale du profil.

    La pente est une estimation empirique dépendante :
    - de la fenêtre retenue ;
    - de la résolution ;
    - du seuil q_floor ;
    - du profil effectivement calculé.

    Elle ne démontre pas une loi asymptotique universelle.

    Le masque ne raccorde pas artificiellement les points non finis.
    """
    if not isinstance(res, ScatteringResult):
        raise TypeError(
            "res doit être une instance de ScatteringResult."
        )

    if res.eps_minus_grid is None:
        raise ValueError(
            "eps_minus_grid est requis pour estimer la pente."
        )

    tail_fraction = _finite_float(
        tail_fraction,
        "tail_fraction",
    )

    q_floor = _validate_nonnegative_float(
        q_floor,
        "q_floor",
    )

    min_points = _validate_integer(
        min_points,
        "min_points",
        minimum=2,
    )

    if not (0.0 < tail_fraction <= 1.0):
        raise ValueError(
            "tail_fraction doit appartenir à ]0, 1]."
        )

    eps = _validate_profile(
        res.eps_minus_grid,
        "eps_minus_grid",
    )

    if q_over_m2 is None:
        q_over_m2, _ = compute_conformal_factor_profile(res)

    q = _validate_profile(
        q_over_m2,
        "q_over_m2",
        expected_length=len(eps),
    )

    qabs = np.abs(q)

    start = max(
        0,
        int(
            np.floor(
                (1.0 - tail_fraction) * len(eps)
            )
        ),
    )

    x = eps[start:]
    y = qabs[start:]

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > q_floor)
    )

    x = x[mask]
    y = y[mask]

    if len(x) < min_points:
        raise ValueError(
            "Nombre insuffisant de points asymptotiques valides : "
            f"{len(x)} < {min_points}."
        )

    lx = np.log(x)
    ly = np.log(y)

    if not (
        np.all(np.isfinite(lx))
        and np.all(np.isfinite(ly))
    ):
        raise FloatingPointError(
            "Les logarithmes utilisés pour l'ajustement "
            "contiennent des valeurs non finies."
        )

    slope, intercept = np.polyfit(
        lx,
        ly,
        deg=1,
    )

    y_fit = (
        intercept
        + slope * lx
    )

    residuals = ly - y_fit

    ss_res = float(
        np.sum(residuals**2)
    )

    ss_tot = float(
        np.sum(
            (ly - np.mean(ly))**2
        )
    )

    if ss_tot > 0.0:
        r2 = float(
            1.0 - ss_res / ss_tot
        )
    else:
        r2 = float("nan")

    if len(lx) > 2 and ss_res >= 0.0:
        residual_variance = (
            ss_res / (len(lx) - 2)
        )

        sxx = float(
            np.sum(
                (lx - np.mean(lx))**2
            )
        )

        if sxx > 0.0:
            slope_stderr = float(
                np.sqrt(
                    residual_variance / sxx
                )
            )
        else:
            slope_stderr = float("nan")
    else:
        slope_stderr = float("nan")

    if not np.isfinite(slope):
        raise FloatingPointError(
            "La pente estimée n'est pas finie."
        )

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "slope_stderr": float(slope_stderr),
        "n_points": float(len(x)),
        "eps_min": float(np.min(x)),
        "eps_max": float(np.max(x)),
        "q_min": float(np.min(y)),
        "q_max": float(np.max(y)),
        "tail_fraction": float(tail_fraction),
        "q_floor": float(q_floor),
    }


# ============================================================================
# TEMPS PROPRE EFFECTIF
# ============================================================================

def compute_bohmian_proper_time(
    res: ScatteringResult,
    omega_sq: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Calcule :

        tau_tilde(r*) =
            integral sqrt(max(Omega², 0)) dr*

    Les valeurs négatives de Omega² sont exclues de l'intégrande
    par la partie positive.

    Cette opération est une convention de calcul. Elle ne démontre
    pas que cette prescription correspond à un temps propre physique.

    Les valeurs non finies provoquent une erreur : aucune intégration
    partielle n'est présentée comme un résultat complet.
    """
    if not isinstance(res, ScatteringResult):
        raise TypeError(
            "res doit être une instance de ScatteringResult."
        )

    rs = _validate_profile(
        res.r_star_grid,
        "r_star_grid",
    )

    if omega_sq is None:
        _, omega_sq = compute_conformal_factor_profile(res)

    omega_sq = _validate_profile(
        omega_sq,
        "omega_sq",
        expected_length=len(rs),
    )

    if len(rs) < 2:
        raise ValueError(
            "Au moins deux points sont nécessaires."
        )

    if not np.all(np.isfinite(rs)):
        raise FloatingPointError(
            "r_star_grid contient des valeurs non finies."
        )

    if not np.all(np.isfinite(omega_sq)):
        raise FloatingPointError(
            "omega_sq contient des valeurs non finies. "
            "L'intégrale complète ne peut pas être calculée."
        )

    if not np.all(np.diff(rs) > 0.0):
        raise ValueError(
            "r_star_grid doit être strictement croissante."
        )

    integrand = np.sqrt(
        np.maximum(omega_sq, 0.0)
    )

    increments = (
        0.5
        * (integrand[1:] + integrand[:-1])
        * np.diff(rs)
    )

    if not np.all(np.isfinite(increments)):
        raise FloatingPointError(
            "Les incréments du temps propre ne sont pas finis."
        )

    tau_cumulative = np.concatenate(
        (
            np.asarray([0.0], dtype=np.float64),
            np.cumsum(increments),
        )
    )

    if not np.all(np.isfinite(tau_cumulative)):
        raise FloatingPointError(
            "L'intégrale cumulative n'est pas finie."
        )

    return (
        tau_cumulative,
        float(tau_cumulative[-1]),
    )


# ============================================================================
# DIAGNOSTICS DE RÉSULTAT
# ============================================================================

def scattering_quality_report(
    res: ScatteringResult,
) -> Dict[str, Any]:
    """
    Produit un rapport de diagnostic logiciel.

    Les statuts décrivent le calcul numérique. Ils ne constituent
    pas une validation physique du modèle.
    """
    if not isinstance(res, ScatteringResult):
        raise TypeError(
            "res doit être une instance de ScatteringResult."
        )

    def finite_or_none(value: Any) -> Optional[float]:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None

        return (
            number
            if np.isfinite(number)
            else None
        )

    return {
        "module_version": MODULE_VERSION,
        "schema_version": RESULT_SCHEMA_VERSION,

        "solver_success": bool(res.solver_success),
        "solver_message": str(res.solver_message),
        "solver_nfev": int(res.solver_nfev),

        "asymptotic_basis": str(res.asymptotic_basis),
        "projection_status": str(res.projection_status),

        "reflection_ratio_defined": bool(
            np.isfinite(res.reflection_ratio)
        ),
        "reflection_ratio": finite_or_none(
            res.reflection_ratio
        ),

        "wronskian_drift_relative": finite_or_none(
            res.wronskian_drift
        ),
        "wronskian_drift_absolute": finite_or_none(
            res.wronskian_absolute_drift
        ),
        "wronskian_initial": finite_or_none(
            res.wronskian_initial
        ),
        "wronskian_final": finite_or_none(
            res.wronskian_final
        ),
        "wronskian_relative_defined": bool(
            res.wronskian_relative_defined
        ),

        "is_high_quality": bool(
            res.is_high_quality
        ),

        "inversion_residual_max": finite_or_none(
            res.inversion_residual_max
        ),
        "finite_potential_fraction": finite_or_none(
            res.finite_potential_fraction
        ),

        "amplitude_in_abs": finite_or_none(
            res.amplitude_in_abs
        ),
        "amplitude_out_abs": finite_or_none(
            res.amplitude_out_abs
        ),

        "k_plus": finite_or_none(
            res.k_plus
        ),
        "k_minus": finite_or_none(
            res.k_minus
        ),
    }


def save_scattering_diagnostics(
    res: ScatteringResult,
    path: str | Path,
) -> None:
    """
    Écrit les diagnostics dans un fichier JSON.

    L'écriture est effectuée dans un fichier temporaire du même
    répertoire, puis déplacée atomiquement vers la destination.
    """
    if not isinstance(res, ScatteringResult):
        raise TypeError(
            "res doit être une instance de ScatteringResult."
        )

    path = Path(path)

    if path.name == "":
        raise ValueError(
            "Le chemin de sortie doit désigner un fichier."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "diagnostics": scattering_quality_report(res),

        "parameters": {
            "M": float(res.params.M),
            "a": float(res.params.a),
            "spin_ratio": float(
                res.params.a / res.params.M
            ),
            "omega": float(res.omega),
            "l": int(res.l),
            "m": int(res.m),
            "mu": float(res.mu),
        },

        "grid": {
            "number_of_points": int(
                len(res.r_star_grid)
            ),
            "r_star_min": float(
                res.r_star_grid[0]
            ),
            "r_star_max": float(
                res.r_star_grid[-1]
            ),
            "r_min": float(
                np.min(res.r_grid)
            ),
            "r_max": float(
                np.max(res.r_grid)
            ),
        },

        "physical_interpretation": {
            "reflection_ratio_is_amplitude_ratio": True,
            "affine_coefficients_are_scattering_amplitudes": False,
            "numerical_quality_is_physical_validation": False,
        },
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

        temporary_path = Path(temporary_name)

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
            os.fsync(handle.fileno())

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


# ============================================================================
# DIAGNOSTICS COMPLÉMENTAIRES DES PROFILS
# ============================================================================

def profile_quality_report(
    res: ScatteringResult,
    q_over_m2: Optional[np.ndarray] = None,
    omega_sq: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Résume la qualité numérique des profils conformes.

    Cette fonction ne modifie pas les tableaux fournis.
    """
    if q_over_m2 is None or omega_sq is None:
        computed_q, computed_omega = (
            compute_conformal_factor_profile(res)
        )

        if q_over_m2 is None:
            q_over_m2 = computed_q

        if omega_sq is None:
            omega_sq = computed_omega

    q = _validate_profile(
        q_over_m2,
        "q_over_m2",
        expected_length=len(res.r_star_grid),
    )

    omega = _validate_profile(
        omega_sq,
        "omega_sq",
        expected_length=len(res.r_star_grid),
    )

    finite_q = np.isfinite(q)
    finite_omega = np.isfinite(omega)

    q_values = q[finite_q]
    omega_values = omega[finite_omega]

    negative_omega_count = int(
        np.count_nonzero(
            omega[finite_omega] < 0.0
        )
    )

    return {
        "number_of_points": int(len(q)),
        "finite_q_count": int(np.count_nonzero(finite_q)),
        "finite_omega_count": int(
            np.count_nonzero(finite_omega)
        ),
        "finite_q_fraction": float(np.mean(finite_q)),
        "finite_omega_fraction": float(
            np.mean(finite_omega)
        ),
        "negative_omega_count": negative_omega_count,
        "sign_changes_omega": int(
            count_sign_changes(omega)
        ),
        "q_min": (
            float(np.min(q_values))
            if q_values.size
            else None
        ),
        "q_max": (
            float(np.max(q_values))
            if q_values.size
            else None
        ),
        "omega_sq_min": (
            float(np.min(omega_values))
            if omega_values.size
            else None
        ),
        "omega_sq_max": (
            float(np.max(omega_values))
            if omega_values.size
            else None
        ),
    }


# ============================================================================
# INTERFACE EN LIGNE DE COMMANDE
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Solveur radial de Carter et analyseur du facteur "
            "conforme bohmien dans la région inter-horizons de Kerr."
        )
    )

    parser.add_argument(
        "--M",
        type=float,
        default=1.0,
        help="Masse du trou noir.",
    )

    parser.add_argument(
        "--a",
        type=float,
        default=0.9,
        help="Paramètre de spin de Kerr, 0 < a < M.",
    )

    parser.add_argument(
        "--omega",
        type=float,
        default=0.8,
        help="Fréquence du champ.",
    )

    parser.add_argument(
        "--l",
        type=int,
        default=1,
        help="Mode multipolaire l.",
    )

    parser.add_argument(
        "--m",
        type=int,
        default=1,
        help="Mode azimutal m.",
    )

    parser.add_argument(
        "--mu",
        type=float,
        default=0.0,
        help="Masse scalaire du champ.",
    )

    parser.add_argument(
        "--r-star-min",
        type=float,
        default=-35.0,
        help="Borne inférieure de la grille tortue.",
    )

    parser.add_argument(
        "--r-star-max",
        type=float,
        default=35.0,
        help="Borne supérieure de la grille tortue.",
    )

    parser.add_argument(
        "--num-points",
        type=int,
        default=4000,
        help="Nombre de points radiaux.",
    )

    parser.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_RTOL,
        help="Tolérance relative du solveur.",
    )

    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help="Tolérance absolue du solveur.",
    )

    parser.add_argument(
        "--theta",
        type=float,
        default=np.pi / 4.0,
        help="Angle polaire theta en radians.",
    )

    parser.add_argument(
        "--include-angular-term",
        action="store_true",
        help="Inclure le terme angulaire dans le calcul de Q.",
    )

    parser.add_argument(
        "--hbar-over-m",
        type=float,
        default=1.0,
        help="Facteur hbar/m dans le potentiel quantique.",
    )

    parser.add_argument(
        "--tail-fraction",
        type=float,
        default=0.2,
        help="Fraction terminale utilisée pour l'ajustement Cauchy.",
    )

    parser.add_argument(
        "--diagnostics-json",
        type=str,
        default=None,
        help="Chemin facultatif du rapport JSON.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {MODULE_VERSION}",
    )

    return parser.parse_args()


# ============================================================================
# EXÉCUTION CLI
# ============================================================================

def main() -> int:
    args = parse_args()

    try:
        params = KerrParameters(
            M=args.M,
            a=args.a,
        )

        result = integrate_carter_radial(
            params=params,
            omega=args.omega,
            l=args.l,
            m=args.m,
            mu=args.mu,
            r_star_min=args.r_star_min,
            r_star_max=args.r_star_max,
            num_points=args.num_points,
            rtol=args.rtol,
            atol=args.atol,
        )

        q_over_m2, omega_sq = (
            compute_conformal_factor_profile(
                result,
                theta=args.theta,
                hbar_over_m=args.hbar_over_m,
                include_angular_term=args.include_angular_term,
            )
        )

        finite_q = q_over_m2[
            np.isfinite(q_over_m2)
        ]

        finite_omega = omega_sq[
            np.isfinite(omega_sq)
        ]

        if finite_q.size == 0 or finite_omega.size == 0:
            raise FloatingPointError(
                "Aucune valeur finie dans les profils conformes."
            )

        # --------------------------------------------------------------
        # Ajustement Cauchy.
        # --------------------------------------------------------------

        slope_data: Optional[Dict[str, float]]

        try:
            slope_data = estimate_cauchy_divergence_slope(
                result,
                q_over_m2=q_over_m2,
                tail_fraction=args.tail_fraction,
            )

            slope_error = ""

        except ValueError as exc:
            slope_data = None
            slope_error = str(exc)

        # --------------------------------------------------------------
        # Temps propre effectif.
        # --------------------------------------------------------------

        tau_total: float

        if np.all(np.isfinite(omega_sq)):
            _, tau_total = compute_bohmian_proper_time(
                result,
                omega_sq=omega_sq,
            )
        else:
            tau_total = float("nan")

        # --------------------------------------------------------------
        # Rapports de qualité.
        # --------------------------------------------------------------

        profile_report = profile_quality_report(
            result,
            q_over_m2=q_over_m2,
            omega_sq=omega_sq,
        )

        # --------------------------------------------------------------
        # Affichage.
        # --------------------------------------------------------------

        print("=" * 82)
        print(
            f"KERR RADIAL — BOHMIAN CONFORMAL DIAGNOSTICS "
            f"v{MODULE_VERSION}"
        )
        print("=" * 82)

        print(result.summary())

        print("-" * 82)

        print(f"Masse M                    : {params.M:.10g}")
        print(f"Spin a                     : {params.a:.10g}")
        print(
            f"Rapport a/M                : "
            f"{params.a / params.M:.10g}"
        )

        print(
            f"Horizon externe r_+        : "
            f"{params.r_plus:.12g}"
        )

        print(
            f"Horizon interne r_-        : "
            f"{params.r_minus:.12g}"
        )

        print(
            f"Écart entre horizons       : "
            f"{params.horizon_gap:.12g}"
        )

        print(
            f"kappa_+                    : "
            f"{params.kappa_plus:.8e}"
        )

        print(
            f"|kappa_-|                  : "
            f"{params.kappa_minus:.8e}"
        )

        print(
            f"Omega_H^+                  : "
            f"{params.omega_H_plus:.12g}"
        )

        print(
            f"Omega_H^-                  : "
            f"{params.omega_H_minus:.12g}"
        )

        print("-" * 82)

        print(
            f"Points radiaux             : "
            f"{len(result.r_star_grid)}"
        )

        print(
            f"Évaluations RHS             : "
            f"{result.solver_nfev}"
        )

        print(
            f"Dérive Wronskien relative   : "
            f"{result.wronskian_drift:.8e}"
        )

        print(
            f"Dérive Wronskien absolue   : "
            f"{result.wronskian_absolute_drift:.8e}"
        )

        print(
            f"Wronskien initial           : "
            f"{result.wronskian_initial:.8e}"
        )

        print(
            f"Wronskien final             : "
            f"{result.wronskian_final:.8e}"
        )

        print(
            f"Résidu max. inversion       : "
            f"{result.inversion_residual_max:.8e}"
        )

        print(
            f"Fraction potentiel fini     : "
            f"{result.finite_potential_fraction:.8f}"
        )

        print(
            f"Qualité numérique interne   : "
            f"{result.is_high_quality}"
        )

        print(
            f"Base asymptotique           : "
            f"{result.asymptotic_basis}"
        )

        print(
            f"Statut projection            : "
            f"{result.projection_status}"
        )

        print("-" * 82)

        print(
            "Plage Q/m²                  : "
            f"[{np.min(finite_q):+.8e}, "
            f"{np.max(finite_q):+.8e}]"
        )

        print(
            "Plage Omega²                : "
            f"[{np.min(finite_omega):+.8e}, "
            f"{np.max(finite_omega):+.8e}]"
        )

        print(
            f"Changements de signe Omega² : "
            f"{count_sign_changes(omega_sq)}"
        )

        print(
            f"Points Omega² négatifs      : "
            f"{profile_report['negative_omega_count']}"
        )

        print(
            f"Fraction Q/m² finie         : "
            f"{profile_report['finite_q_fraction']:.6f}"
        )

        print(
            f"Fraction Omega² finie       : "
            f"{profile_report['finite_omega_fraction']:.6f}"
        )

        print("-" * 82)

        if slope_data is not None:
            print(
                f"Pente Cauchy p              : "
                f"{slope_data['slope']:+.8f}"
            )

            print(
                f"Erreur standard pente       : "
                f"{slope_data['slope_stderr']:.8e}"
            )

            print(
                f"R² ajustement                : "
                f"{slope_data['r2']:.8f}"
            )

            print(
                "Fenêtre eps_- ajustée       : "
                f"[{slope_data['eps_min']:.8e}, "
                f"{slope_data['eps_max']:.8e}]"
            )

            print(
                f"Points ajustement            : "
                f"{int(slope_data['n_points'])}"
            )

        else:
            print(
                "Pente Cauchy p              : NON ÉVALUÉE"
            )

            print(
                f"Motif                       : {slope_error}"
            )

        print(
            f"Temps propre effectif        : "
            f"{tau_total:.12e}"
        )

        print(
            f"eps_- terminal               : "
            f"{result.eps_minus_grid[-1]:.8e}"
        )

        print(
            f"eps_+ initial                : "
            f"{result.eps_plus_grid[0]:.8e}"
        )

        print("=" * 82)

        # --------------------------------------------------------------
        # Export JSON.
        # --------------------------------------------------------------

        if args.diagnostics_json:
            save_scattering_diagnostics(
                result,
                args.diagnostics_json,
            )

            print(
                "Rapport JSON sauvegardé : "
                f"{Path(args.diagnostics_json).resolve()}"
            )

        print()
        print(
            "NOTE : les diagnostics numériques ne constituent pas "
            "une validation physique du modèle radial ou de "
            "l'interprétation bohmienne."
        )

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
            f"ERREUR : {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
