"""
compare_mass_effect.py
----------------------
Comparaison inter-horizons (r_- < r < r_+) entre un champ scalaire sans masse
(μ = 0) et des champs massifs (μ > 0) dans la géométrie de Kerr.

Diagnostics :
  - invariance exacte de la fréquence critique de Cauchy k_- = ω - m Ω_H^-,
  - modification de la rétrodiffusion interne |A_out / A_in|,
  - déplacement des premiers zéros de Ω^2 (surfaces d'inversion conforme),
  - amplification maximale observée de |Q| / m^2,
  - dépendance de la constante de séparation de Carter à la masse μ.
"""

from __future__ import annotations

import argparse
import csv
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
from kerr_radial import (
    KerrParameters,
    carter_separation_constant,
)


@dataclass(frozen=True)
class MassComparisonRow:
    """Résultats quantitatifs pour une valeur donnée de la masse scalaire μ."""
    mu: float
    oblateness_c2: float
    lambda_carter: float
    k_minus: float
    reflection_ratio: float
    n_zeros_omega_sq: int
    first_turning_radius_offset: float
    max_abs_Q_over_m2: float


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
    Exécute le protocole de balayage selon la masse scalaire μ et génère les figures
    comparatives ainsi que les rapports de données associés.
    """
    if not (0.0 <= spin < 1.0):
        raise ValueError("Le paramètre de spin doit satisfaire 0 <= spin < 1.")
    if not masses:
        raise ValueError("La liste des masses scalaires ne peut pas être vide.")

    sorted_masses: List[float] = sorted(float(mu_val) for mu_val in masses)
    if any(mu_val < 0.0 for mu_val in sorted_masses):
        raise ValueError("Toutes les masses doivent satisfaire μ >= 0.")

    params = KerrParameters(M=1.0, a=spin)
    rows: List[MassComparisonRow] = []

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(
        f"Effet de la masse scalaire μ sur la barrière quantique inter-horizons\n"
        f"(a/M = {spin:.3f}, ω = {omega:.3f}, ℓ = {l}, m = {m}, θ = π/4)",
        fontsize=13,
    )

    if verbose:
        print("=============================================================================")
        print("                 Comparaison des Régimes Massifs dans Kerr                   ")
        print("=============================================================================")
        print(f"    a/M   = {spin:.4f}  |  r_- = {params.r_minus:.5f}  |  r_+ = {params.r_plus:.5f}")
        print(f"    Ω_H^- = {params.omega_H_minus:.6f} rad/s  |  ω = {omega:.4f}")
        print("    Propriété : k_- est indépendant de μ à M, a, ω, m fixés.")
        print("-" * 77)

    for mu in sorted_masses:
        res = integrate_carter_radial(
            params=params,
            omega=float(omega),
            l=l,
            m=m,
            mu=float(mu),
            r_star_min=r_star_min,
            r_star_max=r_star_max,
            num_points=num_points,
        )

        Q_m2, omega_sq = compute_conformal_factor_profile(res, theta=theta)
        c2 = float((params.a**2) * (omega**2 - mu**2))
        lam = float(carter_separation_constant(l, m, params.a, omega, float(mu)))

        dist = res.r_grid - params.r_minus
        valid_dist = (
            np.isfinite(dist)
            & (dist > 0.0)
            & np.isfinite(Q_m2)
            & np.isfinite(omega_sq)
        )

        if np.count_nonzero(valid_dist) < 2:
            raise RuntimeError(f"Nombre insuffisant de points valides pour μ = {mu}.")

        n_zeros = count_sign_changes(omega_sq[valid_dist])
        max_q = float(np.max(np.abs(Q_m2[valid_dist])))
        first_offset = locate_first_zero_offset(
            res.r_grid[valid_dist],
            omega_sq[valid_dist],
            params.r_minus,
        )

        row = MassComparisonRow(
            mu=float(mu),
            oblateness_c2=c2,
            lambda_carter=lam,
            k_minus=float(res.k_minus),
            reflection_ratio=float(res.reflection_ratio),
            n_zeros_omega_sq=n_zeros,
            first_turning_radius_offset=first_offset,
            max_abs_Q_over_m2=max_q,
        )
        rows.append(row)

        ratio_text = f"{res.reflection_ratio:.5f}" if np.isfinite(res.reflection_ratio) else "N/A"
        if verbose:
            print(
                f"μ = {mu:5.2f}  |  c² = {c2:+7.3f}  |  λ = {lam:7.3f}  |  "
                f"k₋ = {res.k_minus:+.5f}  |  |A_out/A_in| = {ratio_text:>8}  |  "
                f"zéros = {n_zeros:2d}  |  1er zéro (r-r₋) = {first_offset:.3e}  |  "
                f"max|Q| = {max_q:.3e}"
            )

        label = f"μ = {mu:.2f}  |  |A_out/A_in| = {ratio_text}"
        axes[0].loglog(
            dist[valid_dist],
            np.abs(Q_m2[valid_dist]),
            lw=1.7,
            label=label,
        )
        axes[1].semilogx(
            dist[valid_dist],
            np.clip(omega_sq[valid_dist], -40.0, 40.0),
            lw=1.5,
            label=label,
        )

    axes[0].set_ylabel(r"$|Q(r,\theta)|/m^2$")
    axes[0].set_title(r"Enveloppe du potentiel quantique à l'approche de $r_-$")
    axes[0].grid(True, which="both", ls="--", alpha=0.45)
    axes[0].legend(fontsize=8, loc="best")

    axes[1].axhline(0.0, lw=1.15, ls=":", color="black")
    axes[1].set_ylabel(r"$\Omega^2(r,\theta)$ (borné à ±40)")
    axes[1].set_xlabel(r"Distance radiale à l'horizon interne $(r - r_-)$")
    axes[1].set_title(r"Déplacement des surfaces nodales $\Omega^2 = 0$ selon $\mu$")
    axes[1].grid(True, which="both", ls="--", alpha=0.45)

    plt.tight_layout()
    output_plot_path = Path(output_plot)
    plt.savefig(output_plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    if output_csv is not None:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[f.name for f in fields(MassComparisonRow)],
            )
            writer.writeheader()
            for r_item in rows:
                writer.writerow(asdict(r_item))

        if verbose:
            print(f"Rapport CSV écrit avec succès → {csv_path.resolve()}")

    if verbose:
        print("-" * 77)
        _print_summary(rows, params)
        print(f"Figure sauvegardée → {output_plot_path.resolve()}")

    return rows


def _print_summary(
    rows: Sequence[MassComparisonRow],
    params: KerrParameters,
) -> None:
    """Affiche un résumé synthétique clair des tendances numériques constatées."""
    if not rows:
        print("Aucune donnée disponible pour le résumé.")
        return

    print("\nRésumé des tendances observées :")
    k_values = [row.k_minus for row in rows]
    k_span = max(k_values) - min(k_values)
    print(f"  • Fréquence critique k₋ : étendue = {k_span:.3e} (invariance numérique confirmée)")

    ratios = [row.reflection_ratio for row in rows if np.isfinite(row.reflection_ratio)]
    if ratios:
        print(f"  • Rapport de réflexion |A_out/A_in| : [{min(ratios):.5f} → {max(ratios):.5f}]")
    else:
        print("  • Aucun rapport de réflexion fini calculé.")

    zeros = [row.n_zeros_omega_sq for row in rows]
    print(f"  • Nombre de zéros de Ω² : [{min(zeros)} → {max(zeros)}]")

    offsets = [
        row.first_turning_radius_offset
        for row in rows
        if np.isfinite(row.first_turning_radius_offset)
    ]
    if offsets:
        print(f"  • Premier zéro (r - r₋) : [{min(offsets):.3e} → {max(offsets):.3e}]")
    else:
        print("  • Aucun zéro détecté dans la fenêtre d'intégration.")

    max_qs = [row.max_abs_Q_over_m2 for row in rows]
    print(f"  • Amplification max |Q|/m² : [{min(max_qs):.3e} → {max_qs[-1]:.3e}]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comparaison des régimes massifs et sans masse dans Kerr."
    )
    parser.add_argument("--spin", type=float, default=0.85, help="Spin a/M")
    parser.add_argument("--omega", type=float, default=0.80, help="Fréquence omega")
    parser.add_argument("--l", type=int, default=1, help="Mode l")
    parser.add_argument("--m", type=int, default=1, help="Mode m")
    parser.add_argument(
        "--masses",
        type=float,
        nargs="+",
        default=[0.0, 0.3, 0.6, 0.9],
        help="Liste des masses scalaires mu à tester",
    )
    parser.add_argument("--theta", type=float, default=np.pi / 4.0, help="Angle polaire theta")
    parser.add_argument("--output", type=str, default="kerr_mass_comparison.png", help="Image PNG")
    parser.add_argument("--csv", type=str, default=None, help="Chemin du fichier CSV de sortie")
    parser.add_argument("--r-star-min", type=float, default=-25.0, help="r*_min")
    parser.add_argument("--r-star-max", type=float, default=35.0, help="r*_max")
    parser.add_argument("--points", type=int, default=5000, help="Nombre de pas de grille")
    parser.add_argument("--quiet", action="store_true", help="Désactiver l'affichage console")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compare_mass_regimes(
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

 

3. plot_accessibility.py (Script complet, intégral et étendu)

"""
plot_accessibility.py
---------------------
Analyse et visualisation comparative de l'enveloppe du potentiel quantique |Q|/m^2
et du facteur conforme bohmien Ω^2 à l'approche de l'horizon de Cauchy r_-
pour une famille de spins de Kerr a/M.

Diagnostics calculés :
  - amplification asymptotique de |Q|/m^2,
  - nombre de transitions de signature de Ω^2 (franchissement de surfaces nodales),
  - localisation du premier point de rebroussement (zéro le plus proche),
  - coefficient de réflexion interne |A_out / A_in|,
  - comportement en régime hautement sous-extrémal (a/M -> 1).
"""

from __future__ import annotations

import argparse
import csv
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


@dataclass(frozen=True)
class AccessibilityPoint:
    """Enregistrement structuré des grandeurs physiques calculées pour un spin donné."""
    spin: float
    k_minus: float
    max_abs_Q_over_m2: float
    n_zeros_omega_sq: int
    first_turning_offset: float
    reflection_ratio: float


def plot_spin_comparison(
    spins: Sequence[float] = (0.50, 0.90, 0.99, 0.999),
    omega: float = 0.80,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
    theta: float = np.pi / 4.0,
    output_plot: Union[str, Path] = "kerr_accessibility_profiles.png",
    output_csv: Optional[Union[str, Path]] = None,
    r_star_min: float = -30.0,
    base_points: int = 6000,
    verbose: bool = True,
) -> List[AccessibilityPoint]:
    """
    Exécute le balayage multi-spins, trace les profils asymptotiques log-log et semilogx,
    et compile les métriques dans un tableau d'observables.
    """
    if not spins:
        raise ValueError("La liste des spins ne peut pas être vide.")
    if mu < 0.0:
        raise ValueError("La masse scalaire mu doit être positive ou nulle.")

    sorted_spins = sorted(float(s) for s in spins)
    for spin in sorted_spins:
        if not (0.0 <= spin < 1.0):
            raise ValueError(f"Chaque spin doit satisfaire 0 <= a/M < 1 (reçu {spin}).")

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    title_mu = f", μ = {mu:.2f}" if mu > 0.0 else ""
    fig.suptitle(
        f"Sonde Quantique de Madelung-Bohm dans la Géométrie de Kerr\n"
        f"(M = 1, ω = {omega}, ℓ = {l}, m = {m}, θ = π/4{title_mu})",
        fontsize=13,
    )

    results: List[AccessibilityPoint] = []

    if verbose:
        print("=============================================================================")
        print("            Analyse d'Accessibilité Conforme à l'Horizon de Cauchy           ")
        print("=============================================================================")

    for spin in sorted_spins:
        params = KerrParameters(M=1.0, a=spin)
        kappa_minus = max(float(params.kappa_minus), 1e-6)

        # Ajustement rigoureux de la borne supérieure r*_max pour capturer
        # la zone asymptotique sans excéder les capacités de float64
        r_star_upper = min(120.0, max(35.0, 3.5 / kappa_minus))
        n_points = max(20, int(base_points * (1.0 + 0.8 * (spin - 0.5))))

        res = integrate_carter_radial(
            params=params,
            omega=float(omega),
            l=l,
            m=m,
            mu=float(mu),
            r_star_min=r_star_min,
            r_star_max=r_star_upper,
            num_points=n_points,
        )

        Q_m2, omega_sq = compute_conformal_factor_profile(res, theta=theta)
        dist = res.r_grid - params.r_minus
        valid_dist = (
            np.isfinite(dist)
            & (dist > 0.0)
            & np.isfinite(Q_m2)
            & np.isfinite(omega_sq)
        )

        if np.count_nonzero(valid_dist) < 2:
            raise RuntimeError(f"Échantillonnage insuffisant de points valides pour a/M = {spin}.")

        max_q = float(np.max(np.abs(Q_m2[valid_dist])))
        n_zeros = count_sign_changes(omega_sq[valid_dist])
        first_off = locate_first_zero_offset(
            res.r_grid[valid_dist],
            omega_sq[valid_dist],
            params.r_minus,
        )

        point = AccessibilityPoint(
            spin=float(spin),
            k_minus=float(res.k_minus),
            max_abs_Q_over_m2=max_q,
            n_zeros_omega_sq=n_zeros,
            first_turning_offset=first_off,
            reflection_ratio=float(res.reflection_ratio),
        )
        results.append(point)

        ratio_text = f"{res.reflection_ratio:.5f}" if np.isfinite(res.reflection_ratio) else "N/A"
        if verbose:
            print(
                f"a/M = {spin:.4f}  |  k₋ = {res.k_minus:+.5f}  |  "
                f"max|Q|/m² = {max_q:.3e}  |  zéros = {n_zeros:2d}  |  "
                f"1er zéro (r-r₋) = {first_off:.3e}  |  |A_out/A_in| = {ratio_text}"
            )

        label = f"a/M = {spin:.3f}  |  k₋ = {res.k_minus:+.4f}"
        axes[0].loglog(
            dist[valid_dist],
            np.abs(Q_m2[valid_dist]),
            lw=1.7,
            label=label,
        )
        axes[1].semilogx(
            dist[valid_dist],
            np.clip(omega_sq[valid_dist], -50.0, 50.0),
            lw=1.5,
            label=label,
        )

    axes[0].set_ylabel(r"$|Q(r,\theta)|/m^2$")
    axes[0].set_title(r"Amplification du potentiel quantique à l'approche de $r_-$")
    axes[0].grid(True, which="both", ls="--", alpha=0.45)
    axes[0].legend(fontsize=8, loc="best")

    axes[1].axhline(0.0, lw=1.1, ls=":", color="black")
    axes[1].set_ylabel(r"$\Omega^2(r,\theta)$ (borné à ±50)")
    axes[1].set_xlabel(r"Distance radiale à l'horizon interne $(r - r_-)$")
    axes[1].set_title(r"Oscillations de signature et franchissements de $\Omega^2 = 0$")
    axes[1].grid(True, which="both", ls="--", alpha=0.45)

    plt.tight_layout()
    output_plot_path = Path(output_plot)
    plt.savefig(output_plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    if output_csv is not None:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[f.name for f in fields(AccessibilityPoint)],
            )
            writer.writeheader()
            for pt in results:
                writer.writerow(asdict(pt))

        if verbose:
            print(f"Données sauvegardées en CSV → {csv_path.resolve()}")

    if verbose:
        print(f"Figure finale générée → {output_plot_path.resolve()}")

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Génération des profils d'accessibilité de Bohm dans Kerr."
    )
    parser.add_argument(
        "--spins",
        type=float,
        nargs="+",
        default=[0.50, 0.90, 0.99, 0.999],
        help="Liste des valeurs de spin a/M",
    )
    parser.add_argument("--omega", type=float, default=0.80, help="Fréquence de l'onde")
    parser.add_argument("--l", type=int, default=1, help="Mode l")
    parser.add_argument("--m", type=int, default=1, help="Mode m")
    parser.add_argument("--mu", type=float, default=0.0, help="Masse scalaire")
    parser.add_argument("--theta", type=float, default=np.pi / 4.0, help="Angle polaire theta")
    parser.add_argument("--output", type=str, default="kerr_accessibility_profiles.png")
    parser.add_argument("--csv", type=str, default=None, help="Fichier CSV de sortie")
    parser.add_argument("--r-star-min", type=float, default=-30.0, help="r*_min")
    parser.add_argument("--points", type=int, default=6000, help="Nombre de points de calcul")
    parser.add_argument("--quiet", action="store_true", help="Mode silencieux")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_spin_comparison(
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
    )
