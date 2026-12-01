
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compare_mass_effect.py
----------------------

Comparaison inter-horizons (r_- < r < r_+) entre un champ scalaire sans
masse (mu = 0) et des champs massifs (mu > 0) dans la géométrie de Kerr.

Diagnostics :
  - invariance de la fréquence critique de Cauchy k_- = omega - m Omega_H^- ;
  - modification du rapport d'amplitudes internes |A_out / A_in| ;
  - nombre de transitions de signe de Omega^2 ;
  - localisation du premier zéro de Omega^2 depuis l'horizon interne ;
  - amplification maximale observée de |Q| / m^2 ;
  - dépendance de la constante de séparation de Carter à la masse mu.

Précautions numériques :
  - les profils Q et Omega^2 sont filtrés indépendamment ;
  - les lacunes numériques ne sont pas franchies pour compter les
    transitions de signe ou localiser un zéro ;
  - les dimensions des profils sont vérifiées ;
  - les valeurs non calculables sont représentées par NaN ;
  - les fichiers CSV et PNG sont écrits temporairement avant remplacement
    de leur destination.

Limites d'interprétation :
  - |A_out / A_in| est un rapport d'amplitudes, pas un rapport de flux ;
  - un maximum observé sur une grille finie n'est pas une borne
    asymptotique ;
  - les résultats dépendent de la fenêtre d'intégration et de la résolution.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from integrate_modes import (
    compute_conformal_factor_profile,
    integrate_carter_radial,
)

from kerr_radial import (
    KerrParameters,
    carter_separation_constant,
)


# ===========================================================================
# 1. STRUCTURE DES RÉSULTATS
# ===========================================================================

@dataclass(frozen=True)
class MassComparisonRow:
    """Résultats quantitatifs pour une valeur donnée de la masse scalaire mu."""

    mu: float
    oblateness_c2: float
    lambda_carter: float
    k_minus: float
    reflection_ratio: float
    n_zeros_omega_sq: int
    first_turning_radius_offset: float
    max_abs_Q_over_m2: float


# ===========================================================================
# 2. VALIDATION DES PARAMÈTRES
# ===========================================================================

def _finite_float(value: float, name: str) -> float:
    """Convertit une valeur en float fini ou lève ValueError."""

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} doit être un nombre réel fini.") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def _validate_integer(value: int, name: str, minimum: int) -> int:
    """Valide un entier sans accepter silencieusement un float."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} doit être un entier.")

    if not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} doit être un entier.")

    result = int(value)

    if result < minimum:
        raise ValueError(
            f"{name} doit être supérieur ou égal à {minimum}."
        )

    return result


def _validate_mode_numbers(l: int, m: int) -> tuple[int, int]:
    """Valide les nombres quantiques du mode scalaire."""

    l_value = _validate_integer(l, "l", 0)

    if isinstance(m, (bool, np.bool_)):
        raise ValueError("m doit être un entier.")

    if not isinstance(m, (int, np.integer)):
        raise ValueError("m doit être un entier.")

    m_value = int(m)

    if abs(m_value) > l_value:
        raise ValueError("Le mode doit satisfaire |m| <= l.")

    return l_value, m_value


def _validate_masses(masses: Sequence[float]) -> List[float]:
    """Valide et trie les masses scalaires."""

    if isinstance(masses, (str, bytes)):
        raise ValueError("masses doit être une séquence de nombres.")

    try:
        mass_values = list(masses)
    except TypeError as exc:
        raise ValueError(
            "masses doit être une séquence non vide."
        ) from exc

    if len(mass_values) == 0:
        raise ValueError(
            "La liste des masses scalaires ne peut pas être vide."
        )

    result: List[float] = []

    for index, value in enumerate(mass_values):
        mu = _finite_float(value, f"masses[{index}]")

        if mu < 0.0:
            raise ValueError(
                "Toutes les masses doivent satisfaire mu >= 0."
            )

        result.append(mu)

    return sorted(result)


def _validate_configuration(
    spin: float,
    omega: float,
    l: int,
    m: int,
    masses: Sequence[float],
    theta: float,
    r_star_min: float,
    r_star_max: float,
    num_points: int,
) -> tuple[
    float,
    float,
    int,
    int,
    List[float],
    float,
    float,
    float,
    int,
]:
    """Valide l'ensemble des paramètres avant toute intégration."""

    spin_value = _finite_float(spin, "spin")
    omega_value = _finite_float(omega, "omega")
    theta_value = _finite_float(theta, "theta")
    r_min_value = _finite_float(r_star_min, "r_star_min")
    r_max_value = _finite_float(r_star_max, "r_star_max")

    if not 0.0 <= spin_value < 1.0:
        raise ValueError(
            "Le paramètre de spin doit satisfaire 0 <= spin < 1."
        )

    if not 0.0 <= theta_value <= np.pi:
        raise ValueError("theta doit appartenir à l'intervalle [0, pi].")

    if r_min_value >= r_max_value:
        raise ValueError(
            "Il faut satisfaire r_star_min < r_star_max."
        )

    l_value, m_value = _validate_mode_numbers(l, m)
    mass_values = _validate_masses(masses)
    points_value = _validate_integer(num_points, "num_points", 20)

    return (
        spin_value,
        omega_value,
        l_value,
        m_value,
        mass_values,
        theta_value,
        r_min_value,
        r_max_value,
        points_value,
    )


# ===========================================================================
# 3. VALIDATION DES PROFILS NUMÉRIQUES
# ===========================================================================

def _validate_profile_arrays(
    r_grid: np.ndarray,
    q_profile: np.ndarray,
    omega_profile: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vérifie les dimensions et convertit les profils en float64."""

    try:
        r_values = np.asarray(r_grid, dtype=np.float64)
        q_values = np.asarray(q_profile, dtype=np.float64)
        omega_values = np.asarray(omega_profile, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(
            "Impossible de convertir les profils en tableaux numériques."
        ) from exc

    if (
        r_values.ndim != 1
        or q_values.ndim != 1
        or omega_values.ndim != 1
    ):
        raise RuntimeError(
            "Les profils radiaux doivent être unidimensionnels."
        )

    if not (
        r_values.size == q_values.size == omega_values.size
    ):
        raise RuntimeError(
            "Les dimensions de r_grid, Q_m2 et omega_sq "
            "ne sont pas compatibles."
        )

    if r_values.size < 2:
        raise RuntimeError(
            "Le profil radial contient moins de deux points."
        )

    return r_values, q_values, omega_values


# ===========================================================================
# 4. COMPTAGE DES TRANSITIONS DE SIGNE
# ===========================================================================

def _count_segmented_sign_changes(values: np.ndarray) -> int:
    """
    Compte les transitions de signe sans franchir les lacunes non finies.

    Les zéros exacts sont ignorés pour déterminer les signes successifs.

    Exemples :
        +, 0, -      -> une transition
        +, 0, +      -> aucune transition
        +, NaN, -    -> aucune transition entre les deux segments
    """

    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 1:
        raise ValueError(
            "values doit être un tableau unidimensionnel."
        )

    finite = np.isfinite(values)
    total = 0
    index = 0

    while index < values.size:

        if not finite[index]:
            index += 1
            continue

        start = index

        while index < values.size and finite[index]:
            index += 1

        segment = values[start:index]
        nonzero = segment[segment != 0.0]

        if nonzero.size >= 2:
            signs = np.sign(nonzero)

            total += int(
                np.count_nonzero(signs[1:] != signs[:-1])
            )

    return total


# ===========================================================================
# 5. LOCALISATION DU PREMIER ZÉRO
# ===========================================================================

def _find_first_zero_offset(
    r_grid: np.ndarray,
    values: np.ndarray,
    r_inner: float,
) -> float:
    """
    Localise le zéro de values le plus proche de l'horizon interne.

    La recherche utilise :
      - les zéros exacts observés ;
      - les intervalles adjacents finis présentant un changement de signe.

    Aucune interpolation n'est effectuée à travers une valeur non finie.

    L'interpolation entre deux points adjacents est linéaire.

    Retour :
        distance positive r_zero - r_inner ;
        NaN si aucun zéro n'est détecté.
    """

    r_values = np.asarray(r_grid, dtype=np.float64)
    y_values = np.asarray(values, dtype=np.float64)
    inner = _finite_float(r_inner, "r_inner")

    if r_values.ndim != 1 or y_values.ndim != 1:
        raise ValueError(
            "r_grid et values doivent être unidimensionnels."
        )

    if r_values.size != y_values.size:
        raise ValueError(
            "r_grid et values doivent avoir la même dimension."
        )

    if r_values.size < 2:
        return float("nan")

    candidates: List[float] = []

    # Zéros exactement présents sur la grille.
    for index in range(r_values.size):

        r0 = r_values[index]
        y0 = y_values[index]

        if not (np.isfinite(r0) and np.isfinite(y0)):
            continue

        if y0 == 0.0:
            offset = float(r0 - inner)

            if offset > 0.0 and math.isfinite(offset):
                candidates.append(offset)

    # Zéros interpolés entre deux points adjacents.
    for index in range(r_values.size - 1):

        r0 = r_values[index]
        r1 = r_values[index + 1]
        y0 = y_values[index]
        y1 = y_values[index + 1]

        if not (
            np.isfinite(r0)
            and np.isfinite(r1)
            and np.isfinite(y0)
            and np.isfinite(y1)
        ):
            continue

        if y0 == 0.0 or y1 == 0.0:
            continue

        if np.signbit(y0) == np.signbit(y1):
            continue

        denominator = y1 - y0

        if denominator == 0.0 or not np.isfinite(denominator):
            continue

        fraction = -y0 / denominator
        r_zero = r0 + fraction * (r1 - r0)

        if not np.isfinite(r_zero):
            continue

        offset = float(r_zero - inner)

        if offset > 0.0 and math.isfinite(offset):
            candidates.append(offset)

    if not candidates:
        return float("nan")

    return float(min(candidates))


# ===========================================================================
# 6. DIAGNOSTICS INDÉPENDANTS DES PROFILS
# ===========================================================================

def _profile_diagnostics(
    r_grid: np.ndarray,
    q_profile: np.ndarray,
    omega_profile: np.ndarray,
    r_inner: float,
) -> tuple[int, float, float]:
    """
    Calcule les diagnostics des deux profils indépendamment.

    Retour :
        n_zeros :
            nombre de transitions de signe de Omega^2 ;

        first_offset :
            distance du premier zéro de Omega^2 à r_- ;

        max_q :
            maximum observé de |Q|/m^2 sur les points finis.
    """

    r_values, q_values, omega_values = _validate_profile_arrays(
        r_grid,
        q_profile,
        omega_profile,
    )

    valid_q = (
        np.isfinite(r_values)
        & (r_values > r_inner)
        & np.isfinite(q_values)
    )

    valid_omega = (
        np.isfinite(r_values)
        & (r_values > r_inner)
        & np.isfinite(omega_values)
    )

    if np.count_nonzero(valid_q) < 2:
        raise RuntimeError(
            "Nombre insuffisant de points finis pour le profil Q/m^2."
        )

    if np.count_nonzero(valid_omega) < 2:
        raise RuntimeError(
            "Nombre insuffisant de points finis pour le profil Omega^2."
        )

    # Les points situés hors du domaine radial retenu deviennent des
    # lacunes. Le comptage ne peut donc pas les traverser.
    omega_for_count = np.where(
        valid_omega,
        omega_values,
        np.nan,
    )

    n_zeros = _count_segmented_sign_changes(
        omega_for_count
    )

    first_offset = _find_first_zero_offset(
        r_values,
        omega_for_count,
        r_inner,
    )

    max_q = float(
        np.max(np.abs(q_values[valid_q]))
    )

    return n_zeros, first_offset, max_q


# ===========================================================================
# 7. ÉCRITURE ATOMIQUE DU CSV
# ===========================================================================

def _write_csv_atomic(
    path: Union[str, Path],
    rows: Sequence[MassComparisonRow],
) -> Path:
    """Écrit le CSV temporairement avant de remplacer la destination."""

    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        item.name
        for item in fields(MassComparisonRow)
    ]

    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=csv_path.parent,
            prefix=f".{csv_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:

            temporary_path = Path(handle.name)

            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
                extrasaction="raise",
            )

            writer.writeheader()

            for row in rows:
                writer.writerow(asdict(row))

            handle.flush()
            os.fsync(handle.fileno())

        temporary_path.replace(csv_path)

    except Exception:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

        raise

    return csv_path


# ===========================================================================
# 8. ÉCRITURE ATOMIQUE DU GRAPHIQUE
# ===========================================================================

def _save_figure_atomic(
    fig: plt.Figure,
    path: Union[str, Path],
    dpi: int = 220,
) -> Path:
    """Sauvegarde le PNG dans un fichier temporaire avant remplacement."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=".png",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)

        fig.savefig(
            temporary_path,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
        )

        temporary_path.replace(output_path)

    except Exception:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

        raise

    return output_path


# ===========================================================================
# 9. RÉSUMÉ COMPARATIF
# ===========================================================================

def _print_summary(
    rows: Sequence[MassComparisonRow],
    params: KerrParameters,
) -> None:
    """Affiche les tendances numériques observées."""

    if not rows:
        print("Aucune donnée disponible pour le résumé.")
        return

    print("\nRésumé des diagnostics numériques :")

    k_values = np.asarray(
        [row.k_minus for row in rows],
        dtype=np.float64,
    )

    finite_k = k_values[np.isfinite(k_values)]

    if finite_k.size:

        k_span = float(np.ptp(finite_k))

        print(
            "  • Fréquence critique k_- : "
            f"étendue = {k_span:.6e}"
        )

        print(
            "    Invariance attendue à M, a, omega et m fixés ; "
            "écart numérique observé ci-dessus."
        )

    else:
        print(
            "  • Fréquence critique k_- : "
            "aucune valeur finie."
        )

    ratios = np.asarray(
        [row.reflection_ratio for row in rows],
        dtype=np.float64,
    )

    finite_ratios = ratios[np.isfinite(ratios)]

    if finite_ratios.size:
        print(
            "  • Rapport d'amplitudes |A_out/A_in| : "
            f"[{np.min(finite_ratios):.6e}, "
            f"{np.max(finite_ratios):.6e}]"
        )
    else:
        print(
            "  • Aucun rapport d'amplitudes fini calculé."
        )

    zeros = [
        row.n_zeros_omega_sq
        for row in rows
    ]

    print(
        "  • Transitions de signe de Omega^2 : "
        f"[{min(zeros)} → {max(zeros)}]"
    )

    offsets = np.asarray(
        [
            row.first_turning_radius_offset
            for row in rows
        ],
        dtype=np.float64,
    )

    finite_offsets = offsets[np.isfinite(offsets)]

    if finite_offsets.size:
        print(
            "  • Premier zéro détecté, distance à r_- : "
            f"[{np.min(finite_offsets):.6e}, "
            f"{np.max(finite_offsets):.6e}]"
        )
    else:
        print(
            "  • Aucun zéro de Omega^2 détecté dans la fenêtre."
        )

    max_qs = np.asarray(
        [
            row.max_abs_Q_over_m2
            for row in rows
        ],
        dtype=np.float64,
    )

    finite_qs = max_qs[np.isfinite(max_qs)]

    if finite_qs.size:
        print(
            "  • Maximum observé de |Q|/m^2 : "
            f"[{np.min(finite_qs):.6e}, "
            f"{np.max(finite_qs):.6e}]"
        )
    else:
        print(
            "  • Aucun maximum fini de |Q|/m^2."
        )

    lambdas = np.asarray(
        [row.lambda_carter for row in rows],
        dtype=np.float64,
    )

    finite_lambdas = lambdas[np.isfinite(lambdas)]

    if finite_lambdas.size:
        print(
            "  • Constante de séparation de Carter : "
            f"[{np.min(finite_lambdas):.6e}, "
            f"{np.max(finite_lambdas):.6e}]"
        )

    print(
        "  • Géométrie commune : "
        f"r_- = {params.r_minus:.8f}, "
        f"r_+ = {params.r_plus:.8f}"
    )

    print(
        "  • Les maxima et les zéros rapportés sont ceux "
        "de la grille numérique effectivement calculée."
    )


# ===========================================================================
# 10. COMPARAISON PRINCIPALE
# ===========================================================================

def compare_mass_regimes(
    spin: float = 0.85,
    omega: float = 0.80,
    l: int = 1,
    m: int = 1,
    masses: Sequence[float] = (0.0, 0.3, 0.6, 0.9),
    theta: float = np.pi / 4.0,
    r_star_min: float = -25.0,
    r_star_max: float = 35.0,
    num_points: int = 5000,
    output_plot: Union[str, Path] = "kerr_mass_comparison.png",
    output_csv: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> List[MassComparisonRow]:
    """
    Compare les profils inter-horizons pour plusieurs masses scalaires.

    La géométrie de Kerr est maintenue fixe :
        M = 1
        a = spin

    Les paramètres omega, l et m sont également maintenus fixes.

    Le paramètre mu intervient dans :
        - la constante de séparation de Carter ;
        - le potentiel radial ;
        - la solution radiale intégrée ;
        - les profils conformes calculés à partir de cette solution.

    La fréquence critique k_- est une grandeur géométrique et modale.
    Elle ne dépend pas de mu lorsque M, a, omega et m sont fixes.
    """

    (
        spin_value,
        omega_value,
        l_value,
        m_value,
        mass_values,
        theta_value,
        r_min_value,
        r_max_value,
        points_value,
    ) = _validate_configuration(
        spin=spin,
        omega=omega,
        l=l,
        m=m,
        masses=masses,
        theta=theta,
        r_star_min=r_star_min,
        r_star_max=r_star_max,
        num_points=num_points,
    )

    params = KerrParameters(
        M=1.0,
        a=spin_value,
    )

    rows: List[MassComparisonRow] = []

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 9),
        sharex=True,
    )

    fig.suptitle(
        "Effet de la masse scalaire sur les profils inter-horizons de Kerr\n"
        f"(a/M = {spin_value:.3f}, omega = {omega_value:.3f}, "
        f"l = {l_value}, m = {m_value}, "
        f"theta = {theta_value:.3f})",
        fontsize=12,
    )

    if verbose:
        print("=" * 85)
        print(
            "             COMPARAISON DES RÉGIMES MASSIFS DANS KERR"
        )
        print("=" * 85)

        print(
            f"    a/M = {spin_value:.6f}"
            f" | r_- = {params.r_minus:.8f}"
            f" | r_+ = {params.r_plus:.8f}"
        )

        print(
            f"    Omega_H^- = {params.omega_H_minus:.8f}"
            f" | omega = {omega_value:.8f}"
        )

        print(
            "    Paramètres fixes : M, a, omega, l, m et theta."
        )

        print(
            "    Paramètre balayé : masse scalaire mu."
        )

        print(
            "    Propriété attendue : k_- ne dépend pas de mu."
        )

        print("-" * 85)

    try:

        for mu_value in mass_values:

            if verbose:
                print(
                    f"\nCalcul pour mu = {mu_value:.8f}"
                )

            res = integrate_carter_radial(
                params=params,
                omega=omega_value,
                l=l_value,
                m=m_value,
                mu=mu_value,
                r_star_min=r_min_value,
                r_star_max=r_max_value,
                num_points=points_value,
            )

            # Vérification de la présence des attributs nécessaires.
            required_attributes = (
                "r_grid",
                "k_minus",
                "reflection_ratio",
            )

            missing_attributes = [
                name
                for name in required_attributes
                if not hasattr(res, name)
            ]

            if missing_attributes:
                raise RuntimeError(
                    "Le résultat du solveur ne contient pas les "
                    f"attributs requis : {missing_attributes}"
                )

            # Profil conforme.
            q_profile, omega_profile = (
                compute_conformal_factor_profile(
                    res,
                    theta=theta_value,
                )
            )

            r_values, q_values, omega_values = (
                _validate_profile_arrays(
                    res.r_grid,
                    q_profile,
                    omega_profile,
                )
            )

            # Constante d'oblateness et séparation de Carter.
            c2 = float(
                params.a**2
                * (omega_value**2 - mu_value**2)
            )

            lambda_carter = float(
                carter_separation_constant(
                    l_value,
                    m_value,
                    params.a,
                    omega_value,
                    mu_value,
                )
            )

            # Diagnostics indépendants des deux profils.
            n_zeros, first_offset, max_q = (
                _profile_diagnostics(
                    r_values,
                    q_values,
                    omega_values,
                    params.r_minus,
                )
            )

            k_minus_value = float(res.k_minus)
            reflection_value = float(res.reflection_ratio)

            row = MassComparisonRow(
                mu=float(mu_value),
                oblateness_c2=c2,
                lambda_carter=lambda_carter,
                k_minus=k_minus_value,
                reflection_ratio=reflection_value,
                n_zeros_omega_sq=int(n_zeros),
                first_turning_radius_offset=float(first_offset),
                max_abs_Q_over_m2=float(max_q),
            )

            rows.append(row)

            # Distance à l'horizon interne.
            distance = r_values - params.r_minus

            valid_q = (
                np.isfinite(distance)
                & (distance > 0.0)
                & np.isfinite(q_values)
            )

            valid_q_log = (
                valid_q
                & (np.abs(q_values) > 0.0)
            )

            valid_omega = (
                np.isfinite(distance)
                & (distance > 0.0)
                & np.isfinite(omega_values)
            )

            ratio_text = (
                f"{reflection_value:.5f}"
                if np.isfinite(reflection_value)
                else "N/A"
            )

            first_text = (
                f"{first_offset:.3e}"
                if np.isfinite(first_offset)
                else "N/A"
            )

            if verbose:
                print(
                    f"mu = {mu_value:7.3f}"
                    f" | c² = {c2:+9.4f}"
                    f" | lambda = {lambda_carter:10.5f}"
                    f" | k_- = {k_minus_value:+10.6f}"
                    f" | |A_out/A_in| = {ratio_text:>9}"
                    f" | transitions = {n_zeros:3d}"
                    f" | premier zéro = {first_text:>11}"
                    f" | max|Q| = {max_q:.4e}"
                )

            label = (
                f"mu = {mu_value:.2f}"
                f" | |A_out/A_in| = {ratio_text}"
            )

            # Q : masque propre, indépendant de Omega².
            if np.count_nonzero(valid_q_log) >= 2:
                axes[0].loglog(
                    distance[valid_q_log],
                    np.abs(q_values[valid_q_log]),
                    linewidth=1.7,
                    label=label,
                )

            # Omega² : masque propre, indépendant de Q.
            if np.count_nonzero(valid_omega) >= 2:
                axes[1].semilogx(
                    distance[valid_omega],
                    np.clip(
                        omega_values[valid_omega],
                        -40.0,
                        40.0,
                    ),
                    linewidth=1.5,
                    label=label,
                )

        # ------------------------------------------------------------------
        # Mise en forme des graphiques
        # ------------------------------------------------------------------

        axes[0].set_ylabel(
            r"$|Q(r,\theta)|/m^2$"
        )

        axes[0].set_title(
            r"Enveloppe du potentiel quantique à l'approche de $r_-$"
        )

        axes[0].grid(
            True,
            which="both",
            linestyle="--",
            alpha=0.45,
        )

        if axes[0].lines:
            axes[0].legend(
                fontsize=8,
                loc="best",
            )
        else:
            axes[0].text(
                0.5,
                0.5,
                "Aucune donnée positive et finie pour le profil Q",
                transform=axes[0].transAxes,
                ha="center",
                va="center",
            )

        axes[1].axhline(
            0.0,
            linewidth=1.15,
            linestyle=":",
            color="black",
        )

        axes[1].set_ylabel(
            r"$\Omega^2(r,\theta)$ (borné à ±40)"
        )

        axes[1].set_xlabel(
            r"Distance radiale à l'horizon interne $(r-r_-)$"
        )

        axes[1].set_title(
            r"Transitions de signe et surfaces nodales $\Omega^2=0$"
        )

        axes[1].grid(
            True,
            which="both",
            linestyle="--",
            alpha=0.45,
        )

        if axes[1].lines:
            axes[1].legend(
                fontsize=8,
                loc="best",
            )
        else:
            axes[1].text(
                0.5,
                0.5,
                "Aucune donnée finie pour le profil Omega²",
                transform=axes[1].transAxes,
                ha="center",
                va="center",
            )

        fig.tight_layout()

        # ------------------------------------------------------------------
        # Export PNG
        # ------------------------------------------------------------------

        output_plot_path = _save_figure_atomic(
            fig,
            output_plot,
            dpi=220,
        )

    finally:
        plt.close(fig)

    # ----------------------------------------------------------------------
    # Export CSV
    # ----------------------------------------------------------------------

    if output_csv is not None:

        csv_path = _write_csv_atomic(
            output_csv,
            rows,
        )

        if verbose:
            print(
                f"\nRapport CSV écrit : {csv_path.resolve()}"
            )

    # ----------------------------------------------------------------------
    # Résumé
    # ----------------------------------------------------------------------

    if verbose:
        print("-" * 85)

        _print_summary(
            rows,
            params,
        )

        print(
            f"\nFigure sauvegardée : {output_plot_path.resolve()}"
        )

    return rows


# ===========================================================================
# 11. INTERFACE EN LIGNE DE COMMANDE
# ===========================================================================

def parse_args() -> argparse.Namespace:
    """Construit l'interface CLI."""

    parser = argparse.ArgumentParser(
        description=(
            "Comparaison des régimes massifs et sans masse "
            "dans la géométrie inter-horizons de Kerr."
        )
    )

    parser.add_argument(
        "--spin",
        type=float,
        default=0.85,
        help="Spin a/M",
    )

    parser.add_argument(
        "--omega",
        type=float,
        default=0.80,
        help="Fréquence omega",
    )

    parser.add_argument(
        "--l",
        type=int,
        default=1,
        help="Mode l",
    )

    parser.add_argument(
        "--m",
        type=int,
        default=1,
        help="Mode m",
    )

    parser.add_argument(
        "--masses",
        type=float,
        nargs="+",
        default=[0.0, 0.3, 0.6, 0.9],
        help="Liste des masses scalaires mu à tester",
    )

    parser.add_argument(
        "--theta",
        type=float,
        default=np.pi / 4.0,
        help="Angle polaire theta en radians",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="kerr_mass_comparison.png",
        help="Chemin de la figure PNG",
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Chemin du fichier CSV de sortie",
    )

    parser.add_argument(
        "--r-star-min",
        type=float,
        default=-25.0,
        help="Borne inférieure de r*",
    )

    parser.add_argument(
        "--r-star-max",
        type=float,
        default=35.0,
        help="Borne supérieure de r*",
    )

    parser.add_argument(
        "--points",
        type=int,
        default=5000,
        help="Nombre de points de grille",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Désactiver l'affichage console",
    )

    return parser.parse_args()


# ===========================================================================
# 12. POINT D'ENTRÉE
# ===========================================================================

def main() -> List[MassComparisonRow]:
    """Point d'entrée du programme."""

    args = parse_args()

    return compare_mass_regimes(
        spin=args.spin,
        omega=args.omega,
        l=args.l,
        m=args.m,
        masses=args.masses,
        theta=args.theta,
        r_star_min=args.r_star_min,
        r_star_max=args.r_star_max,
        num_points=args.points,
        output_plot=args.output,
        output_csv=args.csv,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
