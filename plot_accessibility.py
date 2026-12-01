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
