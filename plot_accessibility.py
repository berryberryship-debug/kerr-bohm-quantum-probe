
"""
plot_accessibility.py
---------------------

Analyse et visualisation comparative de l'enveloppe du potentiel quantique
|Q|/m² et du facteur conforme bohmien Ω² dans la région inter-horizons
de Kerr, à l'approche de l'horizon interne r_-.

Diagnostics :
  - amplification maximale de |Q|/m² sur le domaine effectivement échantillonné ;
  - nombre de changements de signe de Ω² ;
  - localisation du premier zéro détectable, mesurée depuis r_- ;
  - rapport de réflexion interne lorsque la projection en ondes planes
    est disponible ;
  - fraction de points finis et statut du calcul ;
  - comportement comparatif lorsque a/M tend vers 1.

Limites d'interprétation :
  - max(|Q|/m²) dépend du domaine et de la résolution ;
  - un changement de signe discret ne garantit pas que toutes les racines
    ont été détectées ;
  - le rapport de réflexion n'est interprétable comme rapport d'amplitudes
    de diffusion que si le solveur a effectivement utilisé la base
    asymptotique correspondante ;
  - ce script ne constitue pas, à lui seul, une étude de convergence.

Compatibilité :
  - conserve le nom du module ;
  - conserve plot_spin_comparison et ses paramètres historiques ;
  - conserve les six champs initiaux d'AccessibilityPoint ;
  - ajoute des champs de diagnostic sans supprimer les observables historiques.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from integrate_modes import (
    compute_conformal_factor_profile,
    count_sign_changes,
    integrate_carter_radial,
    locate_first_zero_offset,
)
from kerr_radial import KerrParameters


SCRIPT_VERSION = "2.1.0"

DEFAULT_SPINS = (0.50, 0.90, 0.99, 0.999)
DEFAULT_OMEGA = 0.80
DEFAULT_L = 1
DEFAULT_M = 1
DEFAULT_MU = 0.0
DEFAULT_THETA = math.pi / 4.0
DEFAULT_R_STAR_MIN = -30.0
DEFAULT_BASE_POINTS = 6000

# Le plafond concerne exclusivement le domaine numérique en r*.
# Il ne modifie jamais la valeur physique de kappa_minus.
R_STAR_UPPER_MIN = 35.0
R_STAR_UPPER_MAX = 120.0
R_STAR_UPPER_SCALE = 3.5


@dataclass(frozen=True)
class AccessibilityPoint:
    """
    Résumé des observables calculées pour un spin.

    Les six premiers champs préservent l'interface historique.
    Les champs supplémentaires explicitent la qualité et le domaine
    numérique du résultat.
    """

    spin: float
    k_minus: float
    max_abs_Q_over_m2: float
    n_zeros_omega_sq: int
    first_turning_offset: float
    reflection_ratio: float

    status: str = "success"
    error_message: str = ""
    zero_status: str = "not_evaluated"
    reflection_status: str = "not_evaluated"
    finite_profile_fraction: float = float("nan")
    r_star_max: float = float("nan")
    n_points: int = 0
    asymptotic_basis: str = "unknown"
    projection_status: str = "unknown"


def _finite_float(value: Any, name: str) -> float:
    """Convertit une valeur en float fini."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} doit être un nombre réel, pas un booléen.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} doit être un nombre réel.") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def _positive_integer(value: Any, name: str, minimum: int = 1) -> int:
    """Valide un entier strict, sans accepter les booléens."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} doit être un entier.")

    if not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} doit être un entier.")

    result = int(value)

    if result < minimum:
        raise ValueError(f"{name} doit être supérieur ou égal à {minimum}.")

    return result


def _validate_mode_numbers(l: Any, m: Any) -> tuple[int, int]:
    """Valide les nombres quantiques du mode."""
    l_value = _positive_integer(l, "l", minimum=0)
    m_value = _positive_integer(abs(int(m)), "|m|", minimum=0) if isinstance(
        m, (int, np.integer)
    ) and not isinstance(m, (bool, np.bool_)) else None

    if m_value is None:
        raise ValueError("m doit être un entier.")

    m_value = int(m)

    if abs(m_value) > l_value:
        raise ValueError("Le mode doit satisfaire |m| <= l.")

    return l_value, m_value


def _validate_spins(spins: Sequence[float]) -> List[float]:
    """
    Convertit, valide et trie les spins.

    La borne a/M = 0 est exclue : le calcul considéré ici porte sur
    la géométrie de Kerr avec deux horizons distincts.
    """
    try:
        values = list(spins)
    except TypeError as exc:
        raise ValueError("spins doit être une séquence de nombres.") from exc

    if not values:
        raise ValueError("La liste des spins ne peut pas être vide.")

    converted = [_finite_float(value, "spin") for value in values]

    for spin in converted:
        if not (0.0 < spin < 1.0):
            raise ValueError(
                "Chaque spin doit satisfaire strictement 0 < a/M < 1 "
                f"(valeur reçue : {spin})."
            )

    return sorted(converted)


def _validate_profile_arrays(
    res: Any,
    Q_m2: Any,
    omega_sq: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vérifie la cohérence des profils retournés par integrate_modes.

    Retourne :
        r_grid, Q_m2, omega_sq, dist

    Les tableaux sont copiés sous forme de tableaux float64.
    """
    try:
        r_grid = np.asarray(res.r_grid, dtype=np.float64)
        Q_array = np.asarray(Q_m2, dtype=np.float64)
        omega_array = np.asarray(omega_sq, dtype=np.float64)
        r_minus = float(res.params.r_minus)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(
            "Impossible de récupérer les tableaux ou paramètres "
            "du résultat d'intégration."
        ) from exc

    if (
        r_grid.ndim != 1
        or Q_array.ndim != 1
        or omega_array.ndim != 1
    ):
        raise RuntimeError("Les profils doivent être des tableaux unidimensionnels.")

    if not (
        r_grid.size == Q_array.size == omega_array.size
    ):
        raise RuntimeError(
            "Incohérence de dimensions entre r_grid, Q_m2 et omega_sq."
        )

    if r_grid.size < 2:
        raise RuntimeError("Le profil contient moins de deux points.")

    if not math.isfinite(r_minus):
        raise RuntimeError("La position de l'horizon interne n'est pas finie.")

    dist = r_grid - r_minus

    return r_grid, Q_array, omega_array, dist


def _atomic_savefig(
    fig: plt.Figure,
    output_path: Union[str, Path],
    dpi: int = 220,
) -> Path:
    """Enregistre une figure PNG par remplacement atomique."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".png",
            prefix=f".{path.stem}_",
            dir=str(path.parent),
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)

        fig.savefig(
            temporary_path,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
        )

        os.replace(temporary_path, path)
        temporary_path = None

    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

    return path


def _atomic_save_csv(
    points: Sequence[AccessibilityPoint],
    output_path: Union[str, Path],
) -> Path:
    """Enregistre le tableau CSV par remplacement atomique."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            suffix=".csv",
            prefix=f".{path.stem}_",
            dir=str(path.parent),
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)

            writer = csv.DictWriter(
                handle,
                fieldnames=[field.name for field in fields(AccessibilityPoint)],
                extrasaction="raise",
            )
            writer.writeheader()

            for point in points:
                writer.writerow(asdict(point))

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, path)
        temporary_path = None

    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

    return path


def _atomic_save_json(
    payload: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Enregistre des métadonnées JSON sans NaN ni Infinity."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            prefix=f".{path.stem}_",
            dir=str(path.parent),
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)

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

        os.replace(temporary_path, path)
        temporary_path = None

    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

    return path


def _json_safe(value: Any) -> Any:
    """Convertit récursivement les valeurs en objets compatibles JSON."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if value is None or isinstance(value, (str, int)):
        return value

    return str(value)


def _compute_upper_bound(kappa_minus: float) -> float:
    """
    Calcule la borne supérieure numérique en r*.

    La valeur physique de kappa_minus n'est jamais remplacée.
    Le plafond de 120 est une limite de calcul explicite, pas une
    affirmation sur l'étendue asymptotique physique.
    """
    if not math.isfinite(kappa_minus):
        raise ValueError("kappa_minus doit être fini.")

    if kappa_minus <= 0.0:
        raise ValueError("kappa_minus doit être strictement positif.")

    requested = R_STAR_UPPER_SCALE / kappa_minus

    if not math.isfinite(requested):
        requested = R_STAR_UPPER_MAX

    return min(
        R_STAR_UPPER_MAX,
        max(R_STAR_UPPER_MIN, requested),
    )


def _evaluate_spin(
    spin: float,
    omega: float,
    l: int,
    m: int,
    mu: float,
    theta: float,
    r_star_min: float,
    base_points: int,
    verbose: bool,
) -> tuple[AccessibilityPoint, Optional[Dict[str, np.ndarray]]]:
    """
    Exécute le calcul pour un spin.

    Un échec individuel est enregistré dans AccessibilityPoint.
    Le balayage peut ainsi continuer pour les spins suivants.
    """
    params = KerrParameters(M=1.0, a=spin)

    kappa_minus = _finite_float(
        params.kappa_minus,
        "kappa_minus",
    )
    r_star_upper = _compute_upper_bound(kappa_minus)

    if r_star_min >= r_star_upper:
        raise ValueError(
            f"r_star_min ({r_star_min}) doit être inférieur "
            f"à r_star_max ({r_star_upper})."
        )

    # Résolution uniforme entre les spins : les comparaisons ne doivent
    # pas introduire une variation de résolution dépendant du spin.
    n_points = base_points

    res = integrate_carter_radial(
        params=params,
        omega=omega,
        l=l,
        m=m,
        mu=mu,
        r_star_min=r_star_min,
        r_star_max=r_star_upper,
        num_points=n_points,
    )

    solver_success = bool(getattr(res, "solver_success", True))

    if not solver_success:
        message = str(
            getattr(res, "solver_message", "Échec du solveur.")
        )
        raise RuntimeError(f"Le solveur n'a pas abouti : {message}")

    Q_m2, omega_sq = compute_conformal_factor_profile(
        res,
        theta=theta,
    )

    r_grid, Q_array, omega_array, dist = _validate_profile_arrays(
        res,
        Q_m2,
        omega_sq,
    )

    # Les échantillons invalides sont conservés sous forme de lacunes.
    # Ils ne doivent pas être retirés avant le comptage des changements
    # de signe, car cela relierait artificiellement deux régions séparées.
    valid = (
        np.isfinite(dist)
        & (dist > 0.0)
        & np.isfinite(Q_array)
        & np.isfinite(omega_array)
    )

    finite_count = int(np.count_nonzero(valid))
    finite_fraction = finite_count / float(dist.size)

    if finite_count < 2:
        raise RuntimeError(
            "Moins de deux points physiques et finis sont disponibles."
        )

    # Domaine ordonné par distance croissante à l'horizon interne.
    # Les points invalides sont représentés par NaN afin de préserver
    # les discontinuités de validité dans les diagnostics.
    order = np.argsort(dist, kind="stable")

    sorted_dist = dist[order]
    sorted_Q = Q_array[order].copy()
    sorted_omega = omega_array[order].copy()

    sorted_valid = (
        np.isfinite(sorted_dist)
        & (sorted_dist > 0.0)
        & np.isfinite(sorted_Q)
        & np.isfinite(sorted_omega)
    )

    sorted_Q[~sorted_valid] = np.nan
    sorted_omega[~sorted_valid] = np.nan

    valid_q = np.isfinite(sorted_Q)

    max_q = float(np.max(np.abs(sorted_Q[valid_q])))

    # count_sign_changes doit traiter les valeurs non finies comme
    # des séparations de segments, conformément à son contrat.
    n_zeros = int(count_sign_changes(sorted_omega))

    if n_zeros > 0:
        first_offset = float(
            locate_first_zero_offset(
                sorted_dist,
                sorted_omega,
                0.0,
            )
        )

        if math.isfinite(first_offset):
            zero_status = "localized"
        else:
            zero_status = "sign_change_detected_but_not_localized"
    else:
        first_offset = float("nan")
        zero_status = "no_sign_change_detected"

    raw_reflection = getattr(res, "reflection_ratio", float("nan"))

    try:
        reflection_ratio = float(raw_reflection)
    except (TypeError, ValueError, OverflowError):
        reflection_ratio = float("nan")

    asymptotic_basis = str(
        getattr(res, "asymptotic_basis", "unknown")
    )
    projection_status = str(
        getattr(res, "projection_status", "unknown")
    )

    if not math.isfinite(reflection_ratio):
        reflection_status = "unavailable"
        reflection_ratio = float("nan")
    elif asymptotic_basis != "plane_wave":
        reflection_status = "not_plane_wave_amplitude_ratio"
        reflection_ratio = float("nan")
    elif reflection_ratio < 0.0:
        reflection_status = "invalid_negative_ratio"
        reflection_ratio = float("nan")
    else:
        reflection_status = "available"

    point = AccessibilityPoint(
        spin=float(spin),
        k_minus=float(res.k_minus),
        max_abs_Q_over_m2=max_q,
        n_zeros_omega_sq=n_zeros,
        first_turning_offset=first_offset,
        reflection_ratio=reflection_ratio,
        status="success",
        error_message="",
        zero_status=zero_status,
        reflection_status=reflection_status,
        finite_profile_fraction=float(finite_fraction),
        r_star_max=float(r_star_upper),
        n_points=int(n_points),
        asymptotic_basis=asymptotic_basis,
        projection_status=projection_status,
    )

    profile = {
        "distance": sorted_dist,
        "Q_m2": sorted_Q,
        "omega_sq": sorted_omega,
        "valid": sorted_valid,
    }

    if verbose:
        ratio_text = (
            f"{reflection_ratio:.5e}"
            if math.isfinite(reflection_ratio)
            else "N/A"
        )
        offset_text = (
            f"{first_offset:.5e}"
            if math.isfinite(first_offset)
            else "N/A"
        )

        print(
            f"a/M = {spin:.6f} | "
            f"k₋ = {point.k_minus:+.6e} | "
            f"max|Q|/m² = {max_q:.6e} | "
            f"changements de signe = {n_zeros:3d} | "
            f"premier zéro (r-r₋) = {offset_text} | "
            f"réflexion = {ratio_text} | "
            f"profil fini = {finite_fraction:.3f}"
        )

    return point, profile


def plot_spin_comparison(
    spins: Sequence[float] = DEFAULT_SPINS,
    omega: float = DEFAULT_OMEGA,
    l: int = DEFAULT_L,
    m: int = DEFAULT_M,
    mu: float = DEFAULT_MU,
    theta: float = DEFAULT_THETA,
    output_plot: Union[str, Path] = "kerr_accessibility_profiles.png",
    output_csv: Optional[Union[str, Path]] = None,
    r_star_min: float = DEFAULT_R_STAR_MIN,
    base_points: int = DEFAULT_BASE_POINTS,
    verbose: bool = True,
    output_metadata: Optional[Union[str, Path]] = None,
) -> List[AccessibilityPoint]:
    """
    Compare les profils de plusieurs géométries de Kerr.

    Paramètres historiques conservés :
        spins, omega, l, m, mu, theta, output_plot, output_csv,
        r_star_min, base_points, verbose.

    Paramètre additionnel :
        output_metadata : chemin facultatif d'un fichier JSON de métadonnées.

    Les échecs individuels sont consignés dans les résultats et n'interrompent
    pas le balayage des spins suivants.
    """
    sorted_spins = _validate_spins(spins)

    omega_value = _finite_float(omega, "omega")
    mu_value = _finite_float(mu, "mu")
    theta_value = _finite_float(theta, "theta")
    r_star_min_value = _finite_float(r_star_min, "r_star_min")
    base_points_value = _positive_integer(
        base_points,
        "base_points",
        minimum=20,
    )
    l_value, m_value = _validate_mode_numbers(l, m)

    if mu_value < 0.0:
        raise ValueError("La masse scalaire mu doit être positive ou nulle.")

    if not (0.0 <= theta_value <= math.pi):
        raise ValueError("theta doit appartenir à l'intervalle [0, pi].")

    if not isinstance(verbose, (bool, np.bool_)):
        raise ValueError("verbose doit être un booléen.")

    results: List[AccessibilityPoint] = []
    profiles: List[tuple[AccessibilityPoint, Dict[str, np.ndarray]]] = []

    if verbose:
        print("=" * 105)
        print("ANALYSE COMPARATIVE D'ACCESSIBILITÉ CONFORME — GÉOMÉTRIE DE KERR")
        print("=" * 105)
        print(
            f"ω = {omega_value:.8g} | "
            f"l = {l_value} | m = {m_value} | "
            f"μ = {mu_value:.8g} | θ = {theta_value:.8g} rad"
        )
        print(
            f"r*_min = {r_star_min_value:.8g} | "
            f"points par spin = {base_points_value}"
        )
        print("-" * 105)

    for spin in sorted_spins:
        try:
            point, profile = _evaluate_spin(
                spin=spin,
                omega=omega_value,
                l=l_value,
                m=m_value,
                mu=mu_value,
                theta=theta_value,
                r_star_min=r_star_min_value,
                base_points=base_points_value,
                verbose=verbose,
            )

            results.append(point)
            profiles.append((point, profile))

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"

            failed_point = AccessibilityPoint(
                spin=float(spin),
                k_minus=float("nan"),
                max_abs_Q_over_m2=float("nan"),
                n_zeros_omega_sq=-1,
                first_turning_offset=float("nan"),
                reflection_ratio=float("nan"),
                status="failed",
                error_message=message,
                zero_status="not_evaluated",
                reflection_status="not_evaluated",
                finite_profile_fraction=float("nan"),
                r_star_max=float("nan"),
                n_points=base_points_value,
                asymptotic_basis="unknown",
                projection_status="unknown",
            )

            results.append(failed_point)

            if verbose:
                print(f"a/M = {spin:.6f} | ÉCHEC : {message}")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 9),
        sharex=True,
    )

    title_mu = f", μ = {mu_value:.3g}" if mu_value > 0.0 else ""

    fig.suptitle(
        "Sonde quantique de Madelung–Bohm dans la géométrie de Kerr\n"
        f"(M = 1, ω = {omega_value:.5g}, "
        f"ℓ = {l_value}, m = {m_value}, "
        f"θ = {theta_value:.5g} rad{title_mu})",
        fontsize=12,
    )

    try:
        for point, profile in profiles:
            distance = profile["distance"]
            Q_array = profile["Q_m2"]
            omega_array = profile["omega_sq"]
            valid = profile["valid"]

            label = (
                f"a/M = {point.spin:.4f} | "
                f"k₋ = {point.k_minus:+.3e}"
            )

            # Une échelle logarithmique ne peut pas représenter zéro.
            # Les zéros sont donc exclus du tracé, mais pas des données.
            valid_log = (
                valid
                & np.isfinite(distance)
                & (distance > 0.0)
                & np.isfinite(Q_array)
                & (np.abs(Q_array) > 0.0)
            )

            if np.count_nonzero(valid_log) > 0:
                axes[0].loglog(
                    distance[valid_log],
                    np.abs(Q_array[valid_log]),
                    lw=1.7,
                    label=label,
                )

            valid_omega = (
                valid
                & np.isfinite(distance)
                & (distance > 0.0)
                & np.isfinite(omega_array)
            )

            if np.count_nonzero(valid_omega) > 0:
                # Le clipping est exclusivement graphique.
                # Les valeurs originales restent dans les tableaux
                # utilisés pour les diagnostics et dans le CSV.
                axes[1].semilogx(
                    distance[valid_omega],
                    np.clip(omega_array[valid_omega], -50.0, 50.0),
                    lw=1.5,
                    label=label,
                )

        axes[0].set_ylabel(r"$|Q(r,\theta)|/m^2$")
        axes[0].set_title(
            r"Amplification du potentiel quantique à l'approche de $r_-$"
        )
        axes[0].grid(True, which="both", ls="--", alpha=0.45)

        if profiles:
            axes[0].legend(fontsize=8, loc="best")
        else:
            axes[0].text(
                0.5,
                0.5,
                "Aucun profil exploitable",
                transform=axes[0].transAxes,
                ha="center",
                va="center",
            )

        axes[1].axhline(
            0.0,
            lw=1.1,
            ls=":",
            color="black",
        )
        axes[1].set_ylabel(r"$\Omega^2(r,\theta)$ (affichage borné à ±50)")
        axes[1].set_xlabel(
            r"Distance radiale à l'horizon interne $(r-r_-)$"
        )
        axes[1].set_title(
            r"Changements de signe et franchissements de $\Omega^2=0$"
        )
        axes[1].grid(True, which="both", ls="--", alpha=0.45)

        if profiles:
            axes[1].legend(fontsize=8, loc="best")
        else:
            axes[1].text(
                0.5,
                0.5,
                "Aucun profil exploitable",
                transform=axes[1].transAxes,
                ha="center",
                va="center",
            )

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

        output_plot_path = _atomic_savefig(
            fig,
            output_plot,
        )

    finally:
        plt.close(fig)

    if output_csv is not None:
        csv_path = _atomic_save_csv(
            results,
            output_csv,
        )

        if verbose:
            print(f"CSV sauvegardé : {csv_path.resolve()}")

    if output_metadata is not None:
        metadata = {
            "schema_version": SCRIPT_VERSION,
            "script": "plot_accessibility.py",
            "parameters": {
                "spins": sorted_spins,
                "omega": omega_value,
                "l": l_value,
                "m": m_value,
                "mu": mu_value,
                "theta": theta_value,
                "r_star_min": r_star_min_value,
                "base_points": base_points_value,
                "r_star_upper_rule": {
                    "scale": R_STAR_UPPER_SCALE,
                    "minimum": R_STAR_UPPER_MIN,
                    "maximum": R_STAR_UPPER_MAX,
                    "description": (
                        "Borne numérique en r*, distincte de la valeur "
                        "physique de kappa_minus."
                    ),
                },
            },
            "summary": {
                "number_of_spins": len(results),
                "successful": sum(
                    point.status == "success" for point in results
                ),
                "failed": sum(
                    point.status != "success" for point in results
                ),
            },
            "results": [
                asdict(point) for point in results
            ],
            "interpretation_limits": [
                "max_abs_Q_over_m2 dépend du domaine et de la résolution.",
                "Un comptage discret de changements de signe ne garantit "
                "pas l'identification de toutes les racines.",
                "Le rapport de réflexion est indisponible comme rapport "
                "d'amplitudes lorsque la base utilisée n'est pas plane_wave.",
                "Ce balayage ne constitue pas une étude de convergence.",
                "Le plafond de r_star_max est une limite numérique et "
                "ne prouve pas que le régime asymptotique est atteint.",
            ],
        }

        metadata_path = _atomic_save_json(
            _json_safe(metadata),
            output_metadata,
        )

        if verbose:
            print(f"Métadonnées sauvegardées : {metadata_path.resolve()}")

    if verbose:
        print("-" * 105)
        print(
            f"Figure générée : {Path(output_plot).resolve()}"
        )
        print(
            f"Calculs réussis : "
            f"{sum(point.status == 'success' for point in results)}/{len(results)}"
        )
        print("=" * 105)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Génération des profils d'accessibilité de Bohm "
            "dans la géométrie de Kerr."
        )
    )

    parser.add_argument(
        "--spins",
        type=float,
        nargs="+",
        default=list(DEFAULT_SPINS),
        help="Valeurs de spin a/M, avec 0 < a/M < 1.",
    )
    parser.add_argument(
        "--omega",
        type=float,
        default=DEFAULT_OMEGA,
        help="Fréquence du mode.",
    )
    parser.add_argument(
        "--l",
        type=int,
        default=DEFAULT_L,
        help="Nombre quantique orbital l.",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=DEFAULT_M,
        help="Nombre quantique azimutal m.",
    )
    parser.add_argument(
        "--mu",
        type=float,
        default=DEFAULT_MU,
        help="Masse scalaire.",
    )
    parser.add_argument(
        "--theta",
        type=float,
        default=DEFAULT_THETA,
        help="Angle polaire theta, en radians.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="kerr_accessibility_profiles.png",
        help="Fichier PNG de sortie.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Fichier CSV de sortie.",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Fichier JSON facultatif de métadonnées.",
    )
    parser.add_argument(
        "--r-star-min",
        type=float,
        default=DEFAULT_R_STAR_MIN,
        help="Borne inférieure du domaine en r*.",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=DEFAULT_BASE_POINTS,
        help="Nombre de points d'intégration par spin.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Désactive les messages de progression.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        results = plot_spin_comparison(
            spins=args.spins,
            omega=args.omega,
            l=args.l,
            m=args.m,
            mu=args.mu,
            theta=args.theta,
            output_plot=args.output,
            output_csv=args.csv,
            r_star_min=args.r_star_min,
            base_points=args.points,
            verbose=not args.quiet,
            output_metadata=args.metadata,
        )

    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERREUR : {type(exc).__name__}: {exc}")
        return 2

    failed = sum(point.status != "success" for point in results)

    if failed:
        print(
            f"AVERTISSEMENT : {failed} calcul(s) individuel(s) "
            "ont échoué. Consulter les diagnostics."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
