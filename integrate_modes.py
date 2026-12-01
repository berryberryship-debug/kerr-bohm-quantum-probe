
"""
integrate_modes.py
==================

Intégration numérique de l'équation radiale de Carter dans la région
inter-horizons d'un trou noir de Kerr.

Fonctionnalités
---------------
1. Inversion de r*(r) par variable logarithmique monotone.
2. Conservation explicite des distances aux deux horizons.
3. Intégration complexe de l'équation radiale par DOP853.
4. Extraction des coefficients asymptotiques par projection de
   Wronskien lorsque k_- est suffisamment éloigné de zéro.
5. Bascule vers une représentation affine locale lorsque k_- -> 0,
   sans présenter ces coefficients comme des amplitudes de diffusion.
6. Contrôle de conservation du Wronskien.
7. Calcul du facteur conforme bohmien Omega² et de Q/m².
8. Détection de changements de signe et localisation du premier zéro.
9. Ajustement log-log exploratoire de la divergence près de r_-.
10. Calcul d'un temps propre effectif intégré.
11. Diagnostics numériques et validation des entrées.

Limites physiques à conserver
-----------------------------
- Le potentiel radial est celui du modèle fourni initialement.
  Sa validation physique complète dépend de la transformation radiale
  et de la convention exacte de séparation de Carter adoptées.
- Le facteur conforme calculé ici est une construction du modèle.
  Il ne constitue pas, à lui seul, une validation expérimentale
  d'une métrique bohmienne.
- Le rapport |A_out/A_in| est un rapport d'amplitudes. Il ne doit pas
  être assimilé sans précaution à un coefficient de flux ou de probabilité.
- La base affine utilisée lorsque k_- est proche de zéro ne définit
  pas deux amplitudes de diffusion indépendantes.
- L'inversion de r* conserve les offsets logarithmiques, mais les
  opérations ultérieures qui utilisent directement Delta peuvent
  encore atteindre les limites de représentation float64.

Domaine
-------
Cette implémentation inter-horizons exige :
    M > 0
    0 < a < M

Le cas a=0 est exclu : il ne possède pas l'horizon interne de Kerr
non dégénéré requis par ce protocole.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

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
# CONSTANTES NUMÉRIQUES ET SEUILS
# ============================================================================

K_MINUS_AFFINE_THRESHOLD: float = 1e-6

DEFAULT_RTOL: float = 1e-11
DEFAULT_ATOL: float = 1e-13

DEFAULT_WRONSKIAN_TOLERANCE: float = 1e-6
DEFAULT_AMPLITUDE_FLOOR: float = 1e-30

FLOAT_EPSILON: float = np.finfo(np.float64).eps
FLOAT_TINY: float = np.finfo(np.float64).tiny

RESULT_SCHEMA_VERSION = "2.0"


# ============================================================================
# VALIDATION DES ENTRÉES
# ============================================================================

def _finite_float(value: Any, name: str) -> float:
    """Convertit une entrée en float et refuse NaN et infini."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} doit être numérique.") from exc

    if not np.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def _validate_integer(
    value: Any,
    name: str,
    minimum: Optional[int] = None,
) -> int:
    """Valide un entier sans accepter silencieusement un nombre réel."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} doit être un entier.")

    result = int(value)

    if minimum is not None and result < minimum:
        raise ValueError(f"{name} doit être >= {minimum}.")

    return result


def _validate_mode_numbers(l: int, m: int) -> Tuple[int, int]:
    l = _validate_integer(l, "l", minimum=0)
    m = _validate_integer(m, "m")

    if abs(m) > l:
        raise ValueError(
            f"Les nombres quantiques doivent satisfaire |m| <= l "
            f"(l={l}, m={m})."
        )

    return l, m


def _validate_kerr_inter_horizon(params: KerrParameters) -> None:
    """
    Vérifie que le système possède deux horizons distincts et non nuls.

    Le spin nul est exclu car kappa_minus et Omega_H^- ne décrivent
    alors pas l'horizon interne non dégénéré supposé par le protocole.
    """
    if not isinstance(params, KerrParameters):
        raise TypeError("params doit être une instance de KerrParameters.")

    if not (0.0 < params.a < params.M):
        raise ValueError(
            "Le calcul inter-horizons exige 0 < a < M. "
            "Le cas a=0 ne possède pas l'horizon interne non dégénéré "
            "utilisé dans ce modèle."
        )

    if params.horizon_gap <= 0.0:
        raise ValueError("L'écart entre les horizons doit être positif.")


# ============================================================================
# INVERSION LOGARITHMIQUE DE r*
# ============================================================================

def _invert_r_star_offsets(
    params: KerrParameters,
    r_star: float,
) -> Tuple[float, float, float]:
    """
    Inversion de r* -> (r, eps_minus, eps_plus).

    La fonction utilise la variable logarithmique monotone définie
    dans KerrParameters.r_from_r_star_detailed().

    On ne choisit jamais la branche à partir du signe de r*.

    Retours
    -------
    r_val :
        Rayon de Boyer-Lindquist représentable en float64.
    eps_minus :
        Distance r-r_-.
    eps_plus :
        Distance r_+-r.

    Limite :
        eps_minus ou eps_plus peuvent être arrondis à zéro si leur
        valeur est inférieure au plus petit nombre représentable.
        Dans ce cas, les logarithmes restent accessibles par
        r_from_r_star_detailed(), mais ne sont pas retournés ici.
    """
    _validate_kerr_inter_horizon(params)
    r_star = _finite_float(r_star, "r_star")

    inverse = params.r_from_r_star_detailed(r_star)

    if not np.isfinite(inverse.r):
        raise FloatingPointError("L'inversion a produit un rayon non fini.")

    if not np.isfinite(inverse.eps_minus):
        raise FloatingPointError("eps_minus non fini.")

    if not np.isfinite(inverse.eps_plus):
        raise FloatingPointError("eps_plus non fini.")

    if inverse.eps_minus < 0.0 or inverse.eps_plus < 0.0:
        raise ArithmeticError("Une distance d'horizon est négative.")

    return (
        float(inverse.r),
        float(inverse.eps_minus),
        float(inverse.eps_plus),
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
    Évalue le potentiel effectif W(r) en conservant :

        Delta = -eps_plus * eps_minus

    Cette forme évite de recalculer Delta par soustraction de deux
    rayons presque égaux aux horizons.

    La structure du potentiel est conservée depuis le modèle initial.
    """
    r = _finite_float(r, "r")
    eps_minus = _finite_float(eps_minus, "eps_minus")
    eps_plus = _finite_float(eps_plus, "eps_plus")
    omega = _finite_float(omega, "omega")
    mu = _finite_float(mu, "mu")
    l, m = _validate_mode_numbers(l, m)

    if mu < 0.0:
        raise ValueError("mu doit être positif ou nul.")

    if eps_minus < 0.0 or eps_plus < 0.0:
        raise ValueError("Les offsets d'horizon doivent être positifs ou nuls.")

    a = float(params.a)
    M = float(params.M)

    delta = -eps_plus * eps_minus
    r2_a2 = r * r + a * a

    if r2_a2 <= 0.0:
        raise ArithmeticError("r²+a² doit être strictement positif.")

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
        H_r**2 - delta * (mu**2 * r**2 + lam)
    ) / (r2_a2**2)

    V_geom = (
        delta / (r2_a2**4)
    ) * (
        (2.0 * M * r - 2.0 * a**2) * r2_a2
        + 3.0 * a**2 * delta
    )

    result = U_kin - V_geom

    if not np.isfinite(result):
        raise FloatingPointError(
            "Potentiel radial non fini : "
            f"r={r}, eps_minus={eps_minus}, eps_plus={eps_plus}."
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
        Amplitudes de diffusion uniquement lorsque la base plane
        est utilisée.

    En régime affine :
        A_in et A_out conservent les coefficients locaux historiques
        pour compatibilité d'interface, mais ils ne doivent pas être
        interprétés comme des amplitudes de diffusion.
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

    @property
    def is_high_quality(self) -> bool:
        """
        Indicateur logiciel conservateur.

        Ce statut concerne uniquement la dérive du Wronskien et
        la réussite du solveur. Il ne certifie pas le modèle physique.
        """
        return bool(
            self.solver_success
            and np.isfinite(self.wronskian_drift)
            and self.wronskian_drift < DEFAULT_WRONSKIAN_TOLERANCE
        )

    @property
    def has_plane_wave_projection(self) -> bool:
        return self.asymptotic_basis == "plane_wave"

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
            basis_note = "base affine locale (pas d'amplitudes de diffusion)"

        return (
            f"a/M={self.params.a/self.params.M:.6f} | "
            f"omega={self.omega:.9g} | "
            f"k_+={self.k_plus:+.6e} | "
            f"k_-={self.k_minus:+.6e} | "
            f"|A_out/A_in|={ratio_str} | "
            f"base={basis_note} | "
            f"dérive Wronskien={self.wronskian_drift:.3e} | "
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
        psi(r*_min) = exp(-i k_+ r*_min)
        psi'(r*_min) = -i k_+ psi(r*_min)

    La convention temporelle correspondante doit être conservée
    lors de toute comparaison avec une autre convention de Fourier.
    """
    _validate_kerr_inter_horizon(params)

    omega = _finite_float(omega, "omega")
    mu = _finite_float(mu, "mu")
    r_star_min = _finite_float(r_star_min, "r_star_min")
    r_star_max = _finite_float(r_star_max, "r_star_max")
    rtol = _finite_float(rtol, "rtol")
    atol = _finite_float(atol, "atol")

    l, m = _validate_mode_numbers(l, m)

    num_points = _validate_integer(
        num_points,
        "num_points",
        minimum=20,
    )

    if mu < 0.0:
        raise ValueError("La masse scalaire mu doit être positive ou nulle.")

    if r_star_min >= r_star_max:
        raise ValueError(
            "r_star_min doit être strictement inférieur à r_star_max."
        )

    if rtol <= 0.0 or atol <= 0.0:
        raise ValueError("rtol et atol doivent être strictement positifs.")

    k_plus = float(omega - m * params.omega_H_plus)
    k_minus = float(omega - m * params.omega_H_minus)

    # ------------------------------------------------------------------
    # Condition initiale : mode entrant à l'horizon externe.
    # ------------------------------------------------------------------

    phase_init = -k_plus * r_star_min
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

    # ------------------------------------------------------------------
    # Équation différentielle.
    # ------------------------------------------------------------------

    inversion_cache: Dict[float, Tuple[float, float, float]] = {}

    def get_offsets(r_star_value: float) -> Tuple[float, float, float]:
        key = float(r_star_value)

        if key not in inversion_cache:
            inversion_cache[key] = _invert_r_star_offsets(
                params,
                key,
            )

        return inversion_cache[key]

    def rhs(
        r_star_value: float,
        y_vec: np.ndarray,
    ) -> np.ndarray:
        r_val, eps_minus, eps_plus = get_offsets(r_star_value)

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

        return np.asarray(
            [
                y_vec[2],
                y_vec[3],
                -W_val * y_vec[0],
                -W_val * y_vec[1],
            ],
            dtype=np.float64,
        )

    r_star_eval = np.linspace(
        r_star_min,
        r_star_max,
        num_points,
        dtype=np.float64,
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

    if sol.y.shape[1] != num_points:
        raise RuntimeError(
            "Le solveur n'a pas retourné le nombre de points demandé : "
            f"{sol.y.shape[1]} au lieu de {num_points}."
        )

    if not np.all(np.isfinite(sol.y)):
        raise FloatingPointError(
            "Le solveur a produit des valeurs non finies."
        )

    # ------------------------------------------------------------------
    # Reconstruction des fonctions complexes.
    # ------------------------------------------------------------------

    psi_arr = sol.y[0] + 1j * sol.y[1]
    dpsi_arr = sol.y[2] + 1j * sol.y[3]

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

    if np.any(eps_minus_arr < 0.0) or np.any(eps_plus_arr < 0.0):
        raise ArithmeticError("Offsets négatifs détectés après inversion.")

    # ------------------------------------------------------------------
    # Résidus d'inversion.
    # ------------------------------------------------------------------

    inverse_details = [
        params.r_from_r_star_detailed(float(rs))
        for rs in sol.t
    ]

    inversion_residual_max = float(
        max(abs(item.residual) for item in inverse_details)
    )

    # ------------------------------------------------------------------
    # Potentiel sur la grille.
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

    if finite_potential_fraction < 1.0:
        raise FloatingPointError(
            "Le potentiel radial contient des valeurs non finies."
        )

    # ------------------------------------------------------------------
    # Wronskien et conservation du flux.
    # ------------------------------------------------------------------

    wronskian_series = np.imag(
        np.conj(psi_arr) * dpsi_arr
    )

    w_init = float(wronskian_series[0])
    w_scale = max(abs(w_init), 1e-14)

    wronskian_drift = float(
        np.max(np.abs(wronskian_series - w_init)) / w_scale
    )

    if not np.isfinite(wronskian_drift):
        raise FloatingPointError("Dérive du Wronskien non finie.")

    # ------------------------------------------------------------------
    # Projection asymptotique au voisinage de l'horizon interne.
    # ------------------------------------------------------------------

    rs_end = float(sol.t[-1])
    psi_end = complex(psi_arr[-1])
    dpsi_end = complex(dpsi_arr[-1])

    if abs(k_minus) >= K_MINUS_AFFINE_THRESHOLD:
        # Décomposition :
        # psi = A_in exp(-i k_- r*) + A_out exp(+i k_- r*)
        A_in = (
            0.5
            * (psi_end + 1j * dpsi_end / k_minus)
            * np.exp(1j * k_minus * rs_end)
        )

        A_out = (
            0.5
            * (psi_end - 1j * dpsi_end / k_minus)
            * np.exp(-1j * k_minus * rs_end)
        )

        amplitude_in_abs = float(abs(A_in))
        amplitude_out_abs = float(abs(A_out))

        if amplitude_in_abs > DEFAULT_AMPLITUDE_FLOOR:
            reflection_ratio = float(
                amplitude_out_abs / amplitude_in_abs
            )
            projection_status = "plane_wave_projection"
        else:
            reflection_ratio = float("nan")
            projection_status = "incident_amplitude_below_floor"

        asymptotic_basis = "plane_wave"

    else:
        # k_- -> 0 :
        # approximation locale psi(r*) ~ C0 + C1*r*.
        #
        # Ces coefficients ne sont PAS les amplitudes A_in/A_out
        # d'une décomposition en ondes planes.
        C1 = dpsi_end
        C0 = psi_end - C1 * rs_end

        A_in = C0
        A_out = C1

        amplitude_in_abs = float(abs(C0))
        amplitude_out_abs = float(abs(C1))

        reflection_ratio = float("nan")
        asymptotic_basis = "affine"
        projection_status = "local_affine_coefficients_only"

    return ScatteringResult(
        params=params,
        omega=omega,
        l=l,
        m=m,
        mu=mu,
        k_plus=k_plus,
        k_minus=k_minus,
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
        wronskian_drift=wronskian_drift,
        asymptotic_basis=asymptotic_basis,
        solver_success=bool(sol.success),
        solver_message=str(sol.message),
        solver_nfev=int(sol.nfev),
        projection_status=projection_status,
        amplitude_in_abs=amplitude_in_abs,
        amplitude_out_abs=amplitude_out_abs,
        inversion_residual_max=inversion_residual_max,
        finite_potential_fraction=finite_potential_fraction,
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

    le long de la grille radiale.

    La transformation conservée est :

        R_amp = |psi| / sqrt(r²+a²)

    et la construction du terme radial utilise :

        Box(R_amp)/R_amp

    Les points où Delta est nul ou non représentable peuvent produire
    des valeurs non finies. Ils sont alors signalés par NaN, sans
    remplacement arbitraire par une valeur finie.

    Cette fonction conserve la définition du modèle fourni. La
    signification physique de cette construction dépend de la
    convention de champ et de la métrique conforme adoptée.
    """
    if not isinstance(res, ScatteringResult):
        raise TypeError("res doit être une instance de ScatteringResult.")

    theta = _finite_float(theta, "theta")
    hbar_over_m = _finite_float(hbar_over_m, "hbar_over_m")

    if not (0.0 <= theta <= np.pi):
        raise ValueError("theta doit appartenir à [0, pi].")

    if hbar_over_m < 0.0:
        raise ValueError("hbar_over_m doit être positif ou nul.")

    p = res.params
    r = np.asarray(res.r_grid, dtype=np.float64)
    psi = np.asarray(res.psi, dtype=np.complex128)
    dpsi = np.asarray(res.dpsi_drstar, dtype=np.complex128)

    if r.ndim != 1 or psi.ndim != 1 or dpsi.ndim != 1:
        raise ValueError("Les profils doivent être unidimensionnels.")

    if not (len(r) == len(psi) == len(dpsi)):
        raise ValueError("Les profils radiaux doivent avoir la même longueur.")

    if len(r) < 3:
        raise ValueError("Au moins trois points radiaux sont nécessaires.")

    a = float(p.a)
    M = float(p.M)

    if (
        res.eps_minus_grid is not None
        and res.eps_plus_grid is not None
    ):
        eps_minus = np.asarray(res.eps_minus_grid, dtype=np.float64)
        eps_plus = np.asarray(res.eps_plus_grid, dtype=np.float64)

        if len(eps_minus) != len(r) or len(eps_plus) != len(r):
            raise ValueError("Les offsets et la grille radiale sont incompatibles.")

        delta = -eps_minus * eps_plus

    else:
        delta = (r - p.r_plus) * (r - p.r_minus)

    if res.W_potential is not None:
        W_arr = np.asarray(res.W_potential, dtype=np.float64)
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

    if len(W_arr) != len(r):
        raise ValueError("W_potential et r_grid doivent avoir la même longueur.")

    # ------------------------------------------------------------------
    # Dérivées de l'amplitude de psi.
    # ------------------------------------------------------------------

    amplitude = np.abs(psi)
    amplitude_valid = (
        np.isfinite(amplitude)
        & (amplitude > DEFAULT_AMPLITUDE_FLOOR)
    )

    A_amp = np.where(
        amplitude_valid,
        amplitude,
        np.nan,
    )

    d2psi = -W_arr * psi

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dA_drstar = (
            np.real(np.conj(psi) * dpsi) / A_amp
        )

        d2A_drstar2 = (
            np.abs(dpsi)**2
            + np.real(np.conj(psi) * d2psi)
            - dA_drstar**2
        ) / A_amp

    # ------------------------------------------------------------------
    # Transformation r <-> r*.
    # ------------------------------------------------------------------

    r2_a2 = r**2 + a**2

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dr_drstar = delta / r2_a2

        d2r_drstar2 = (
            dr_drstar
            * (
                (2.0 * r - 2.0 * M) * r2_a2
                - 2.0 * r * delta
            )
            / (r2_a2**2)
        )

    # ------------------------------------------------------------------
    # Transformation d'amplitude radiale.
    # ------------------------------------------------------------------

    f = r2_a2**(-0.5)

    df_dr = -r * r2_a2**(-1.5)

    d2f_dr2 = (
        2.0 * r**2 - a**2
    ) * r2_a2**(-2.5)

    df_drstar = df_dr * dr_drstar

    d2f_drstar2 = (
        d2f_dr2 * dr_drstar**2
        + df_dr * d2r_drstar2
    )

    R_amp = A_amp * f

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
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
    # = (r²+a²)²/Delta * d²R/dr*² + 2r*dR/dr*
    #
    # Cette forme devient singulière lorsque Delta tend vers zéro.
    # On conserve explicitement cette singularité numérique.
    # ------------------------------------------------------------------

    sigma = r**2 + a**2 * np.cos(theta)**2

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d_delta_dR = (
            (r2_a2**2 / delta) * d2R_drstar2
            + 2.0 * r * dR_drstar
        )

        box_R_over_R = (
            d_delta_dR / (sigma * R_amp)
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

        lam = carter_separation_constant(
            res.l,
            res.m,
            a,
            res.omega,
            res.mu,
        )

        angular_eig = (
            lam
            + a**2
            * (res.omega**2 - res.mu**2)
            * np.cos(theta)**2
            - res.m**2 / sin_theta**2
        )

        box_R_over_R = box_R_over_R - angular_eig / sigma

    # ------------------------------------------------------------------
    # Potentiel quantique et facteur conforme.
    # ------------------------------------------------------------------

    Q_over_m2 = -(hbar_over_m**2) * box_R_over_R
    omega_sq = 1.0 + Q_over_m2

    Q_over_m2 = np.asarray(Q_over_m2, dtype=np.float64)
    omega_sq = np.asarray(omega_sq, dtype=np.float64)

    # Les valeurs non finies sont conservées comme NaN pour éviter
    # qu'un export ou un graphique les présente comme des résultats.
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
    Compte les changements de signe après filtrage des valeurs proches
    de zéro.

    Les valeurs non finies sont ignorées. Les zéros tangents et les
    racines multiples sans changement de signe ne sont pas comptés.
    """
    atol = _finite_float(atol, "atol")

    if atol < 0.0:
        raise ValueError("atol doit être positif ou nul.")

    values = np.asarray(arr, dtype=np.float64)

    if values.ndim != 1:
        raise ValueError("arr doit être un tableau unidimensionnel.")

    finite_values = values[np.isfinite(values)]

    if finite_values.size < 2:
        return 0

    signs = np.sign(finite_values)
    signs[np.abs(finite_values) <= atol] = 0.0

    nonzero_signs = signs[signs != 0.0]

    if nonzero_signs.size < 2:
        return 0

    return int(
        np.count_nonzero(
            np.diff(nonzero_signs) != 0.0
        )
    )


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
        r_zero-r_ref

    Retourne NaN lorsqu'aucun changement de signe n'est détecté.

    Limite :
        l'interpolation linéaire fournit une approximation dépendante
        du maillage. Elle ne localise pas les zéros tangents.
    """
    r_ref = _finite_float(r_ref, "r_ref")

    r = np.asarray(r_grid, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)

    if r.ndim != 1 or y.ndim != 1:
        raise ValueError("r_grid et values doivent être unidimensionnels.")

    if len(r) != len(y):
        raise ValueError("r_grid et values doivent avoir la même longueur.")

    if len(r) < 2:
        return float("nan")

    valid = np.isfinite(r) & np.isfinite(y)

    r = r[valid]
    y = y[valid]

    if len(r) < 2:
        return float("nan")

    if np.any(np.diff(r) < 0.0):
        raise ValueError("r_grid doit être monotone croissante.")

    # Un zéro échantillonné exactement est prioritaire.
    exact_zero_indices = np.flatnonzero(y == 0.0)

    if exact_zero_indices.size:
        return float(r[int(exact_zero_indices[0])] - r_ref)

    sign_changes = np.flatnonzero(
        np.signbit(y[:-1]) != np.signbit(y[1:])
    )

    if sign_changes.size == 0:
        return float("nan")

    index = int(sign_changes[0])

    r0 = float(r[index])
    r1 = float(r[index + 1])
    y0 = float(y[index])
    y1 = float(y[index + 1])

    denominator = y1 - y0

    if denominator == 0.0:
        r_zero = 0.5 * (r0 + r1)
    else:
        fraction = -y0 / denominator
        fraction = float(np.clip(fraction, 0.0, 1.0))
        r_zero = r0 + fraction * (r1 - r0)

    return float(r_zero - r_ref)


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

    L'ajustement est descriptif. Il ne démontre pas une loi
    asymptotique universelle ni une divergence physique.
    """
    if res.eps_minus_grid is None:
        raise ValueError(
            "eps_minus_grid est requis pour estimer la pente."
        )

    tail_fraction = _finite_float(
        tail_fraction,
        "tail_fraction",
    )
    q_floor = _finite_float(q_floor, "q_floor")
    min_points = _validate_integer(
        min_points,
        "min_points",
        minimum=2,
    )

    if not (0.0 < tail_fraction <= 1.0):
        raise ValueError("tail_fraction doit appartenir à ]0, 1].")

    if q_floor < 0.0:
        raise ValueError("q_floor doit être positif ou nul.")

    if q_over_m2 is None:
        q_over_m2, _ = compute_conformal_factor_profile(res)

    eps = np.asarray(
        res.eps_minus_grid,
        dtype=np.float64,
    )

    qabs = np.abs(
        np.asarray(q_over_m2, dtype=np.float64)
    )

    if eps.ndim != 1 or qabs.ndim != 1:
        raise ValueError("Les profils doivent être unidimensionnels.")

    if len(qabs) != len(eps):
        raise ValueError(
            "q_over_m2 et eps_minus_grid doivent avoir la même longueur."
        )

    start = max(
        0,
        int(np.floor((1.0 - tail_fraction) * len(eps))),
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

    slope, intercept = np.polyfit(
        lx,
        ly,
        deg=1,
    )

    y_fit = intercept + slope * lx

    ss_res = float(
        np.sum((ly - y_fit)**2)
    )

    ss_tot = float(
        np.sum((ly - np.mean(ly))**2)
    )

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0.0
        else float("nan")
    )

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "n_points": float(len(x)),
        "eps_min": float(np.min(x)),
        "eps_max": float(np.max(x)),
        "q_min": float(np.min(y)),
        "q_max": float(np.max(y)),
        "tail_fraction": float(tail_fraction),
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

        tau_tilde(r*) = integral sqrt(max(Omega², 0)) dr*

    Les valeurs négatives de Omega² sont exclues de l'intégrande
    par la partie positive. Ce choix est une convention de calcul
    à interpréter séparément de la définition physique du modèle.

    Les valeurs non finies ne sont pas remplacées : elles provoquent
    une erreur afin d'éviter une intégrale incomplète présentée
    comme un résultat valide.
    """
    rs = np.asarray(
        res.r_star_grid,
        dtype=np.float64,
    )

    if omega_sq is None:
        _, omega_sq = compute_conformal_factor_profile(res)

    omega_sq = np.asarray(
        omega_sq,
        dtype=np.float64,
    )

    if rs.ndim != 1 or omega_sq.ndim != 1:
        raise ValueError("Les grilles doivent être unidimensionnelles.")

    if len(rs) != len(omega_sq):
        raise ValueError(
            "r_star_grid et omega_sq doivent avoir la même longueur."
        )

    if len(rs) < 2:
        raise ValueError("Au moins deux points sont nécessaires.")

    if not np.all(np.isfinite(rs)):
        raise FloatingPointError("r_star_grid contient des valeurs non finies.")

    if not np.all(np.isfinite(omega_sq)):
        raise FloatingPointError(
            "omega_sq contient des valeurs non finies. "
            "Le temps propre ne peut pas être intégré sans traitement "
            "explicite des points invalides."
        )

    if not np.all(np.diff(rs) > 0.0):
        raise ValueError(
            "r_star_grid doit être strictement monotone croissante."
        )

    integrand = np.sqrt(
        np.maximum(omega_sq, 0.0)
    )

    increments = (
        0.5
        * (integrand[1:] + integrand[:-1])
        * np.diff(rs)
    )

    tau_cumulative = np.concatenate(
        (
            np.asarray([0.0]),
            np.cumsum(increments),
        )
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
    Produit un dictionnaire de diagnostic logiciel.

    Les statuts ne constituent pas une validation physique.
    """
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "solver_success": bool(res.solver_success),
        "solver_message": res.solver_message,
        "solver_nfev": int(res.solver_nfev),
        "asymptotic_basis": res.asymptotic_basis,
        "projection_status": res.projection_status,
        "reflection_ratio_defined": bool(
            np.isfinite(res.reflection_ratio)
        ),
        "reflection_ratio": (
            float(res.reflection_ratio)
            if np.isfinite(res.reflection_ratio)
            else None
        ),
        "wronskian_drift": (
            float(res.wronskian_drift)
            if np.isfinite(res.wronskian_drift)
            else None
        ),
        "is_high_quality": bool(res.is_high_quality),
        "inversion_residual_max": (
            float(res.inversion_residual_max)
            if np.isfinite(res.inversion_residual_max)
            else None
        ),
        "finite_potential_fraction": (
            float(res.finite_potential_fraction)
            if np.isfinite(res.finite_potential_fraction)
            else None
        ),
        "k_plus": float(res.k_plus),
        "k_minus": float(res.k_minus),
    }


def save_scattering_diagnostics(
    res: ScatteringResult,
    path: str | Path,
) -> None:
    """Écrit les diagnostics dans un fichier JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "diagnostics": scattering_quality_report(res),
        "parameters": {
            "M": float(res.params.M),
            "a": float(res.params.a),
            "spin_ratio": float(res.params.a / res.params.M),
            "omega": float(res.omega),
            "l": int(res.l),
            "m": int(res.m),
            "mu": float(res.mu),
        },
        "grid": {
            "number_of_points": int(len(res.r_star_grid)),
            "r_star_min": float(res.r_star_grid[0]),
            "r_star_max": float(res.r_star_grid[-1]),
        },
    }

    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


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
        help="Angle polaire theta.",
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

    return parser.parse_args()


# ============================================================================
# EXÉCUTION CLI
# ============================================================================

def main() -> None:
    args = parse_args()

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

    q_over_m2, omega_sq = compute_conformal_factor_profile(
        result,
        theta=args.theta,
        hbar_over_m=args.hbar_over_m,
        include_angular_term=args.include_angular_term,
    )

    finite_q = q_over_m2[np.isfinite(q_over_m2)]
    finite_omega = omega_sq[np.isfinite(omega_sq)]

    if finite_q.size == 0 or finite_omega.size == 0:
        raise FloatingPointError(
            "Aucune valeur finie dans les profils conformes."
        )

    slope_data: Optional[Dict[str, float]]

    try:
        slope_data = estimate_cauchy_divergence_slope(
            result,
            q_over_m2=q_over_m2,
            tail_fraction=args.tail_fraction,
        )
    except ValueError as exc:
        slope_data = None
        slope_error = str(exc)
    else:
        slope_error = ""

    if np.all(np.isfinite(omega_sq)):
        _, tau_total = compute_bohmian_proper_time(
            result,
            omega_sq=omega_sq,
        )
    else:
        tau_total = float("nan")

    print("=" * 78)
    print("KERR RADIAL — BOHMIAN CONFORMAL DIAGNOSTICS")
    print("=" * 78)

    print(result.summary())

    print("-" * 78)
    print(f"Masse M                   : {params.M:.10g}")
    print(f"Spin a                    : {params.a:.10g}")
    print(f"Rapport a/M               : {params.a / params.M:.10g}")
    print(f"Horizon externe r_+       : {params.r_plus:.12g}")
    print(f"Horizon interne r_-       : {params.r_minus:.12g}")
    print(f"Écart entre horizons      : {params.horizon_gap:.12g}")
    print(f"kappa_+                   : {params.kappa_plus:.8e}")
    print(f"|kappa_-|                 : {params.kappa_minus:.8e}")
    print(f"Omega_H^+                 : {params.omega_H_plus:.12g}")
    print(f"Omega_H^-                 : {params.omega_H_minus:.12g}")

    print("-" * 78)
    print(f"Points radiaux             : {len(result.r_star_grid)}")
    print(f"Évaluations RHS            : {result.solver_nfev}")
    print(f"Dérive Wronskien           : {result.wronskian_drift:.8e}")
    print(f"Résidu maximal inversion   : {result.inversion_residual_max:.8e}")
    print(f"Fraction potentiel fini    : {result.finite_potential_fraction:.8f}")
    print(f"Qualité numérique interne  : {result.is_high_quality}")
    print(f"Base asymptotique          : {result.asymptotic_basis}")
    print(f"Statut projection          : {result.projection_status}")

    print("-" * 78)
    print(
        "Plage Q/m²                 : "
        f"[{np.min(finite_q):+.8e}, {np.max(finite_q):+.8e}]"
    )
    print(
        "Plage Omega²               : "
        f"[{np.min(finite_omega):+.8e}, {np.max(finite_omega):+.8e}]"
    )

    print(
        f"Changements de signe Omega²: "
        f"{count_sign_changes(omega_sq)}"
    )

    if slope_data is not None:
        print(f"Pente Cauchy p              : {slope_data['slope']:+.8f}")
        print(f"R² ajustement               : {slope_data['r2']:.8f}")
        print(
            "Fenêtre eps_- ajustée      : "
            f"[{slope_data['eps_min']:.8e}, {slope_data['eps_max']:.8e}]"
        )
        print(f"Points ajustement           : {int(slope_data['n_points'])}")
    else:
        print("Pente Cauchy p              : NON ÉVALUÉE")
        print(f"Motif                       : {slope_error}")

    print(f"Temps propre effectif       : {tau_total:.12e}")
    print(f"eps_- terminal              : {result.eps_minus_grid[-1]:.8e}")
    print(f"eps_+ initial               : {result.eps_plus_grid[0]:.8e}")

    print("=" * 78)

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
        "NOTE : les diagnostics numériques ne constituent pas une "
        "validation physique du modèle radial ou de l'interprétation "
        "bohmienne."
    )


if __name__ == "__main__":
    main()
