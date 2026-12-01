"""
plot_accessibility.py
---------------------
Compare l'enveloppe du potentiel quantique |Q|/m² et le facteur conforme Ω²
à l'approche de l'horizon de Cauchy r_- pour différents spins a/M.

Diagnostics :
  - amplification de |Q|/m²,
  - nombre de changements de signe de Ω²,
  - position du premier changement de signe,
  - rapport de rétrodiffusion interne,
  - effet optionnel d'une masse scalaire μ > 0.

Les résultats graphiques sont des diagnostics numériques du modèle.
Ils ne constituent pas, à eux seuls, une démonstration analytique
de l'accessibilité ou de l'inaccessibilité de la singularité.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from kerr_radial import KerrParameters
from integrate_modes import (
    compute_conformal_factor_profile,
    integrate_carter_radial,
)


@dataclass(frozen=True)
class AccessibilityPoint:
    """Résumé diagnostique pour un spin donné."""

    spin: float
    k_minus: float
    max_abs_Q_over_m2: float
    n_zeros_omega_sq: int
    first_turning_offset: float
    reflection_ratio: float


def _count_zeros(
    arr: np.ndarray,
    atol: float = 1e-12,
) -> int:
    """Compte les changements de signe en ignorant les valeurs quasi nulles."""
    clean = np.asarray(arr, dtype=float).copy()
    clean[np.abs(clean) < atol] = 0.0

    signs = np.sign(clean)
    nonzero = signs[signs != 0.0]

    if nonzero.size < 2:
        return 0

    return int(np.sum(np.diff(nonzero) != 0.0))


def _first_turning_offset(
    r_grid: np.ndarray,
    omega_sq: np.ndarray,
    r_minus: float,
) -> float:
    """
    Retourne la position du premier changement de signe de Ω².

    Une interpolation linéaire locale est utilisée entre les deux
    points qui encadrent le changement de signe.
    """
    r = np.asarray(r_grid, dtype=float)
    y = np.asarray(omega_sq, dtype=float)

    valid = np.isfinite(r) & np.isfinite(y)

    if np.count_nonzero(valid) < 2:
        return float("nan")

    r = r[valid]
    y = y[valid]

    sign_changes = np.where(
        np.signbit(y[:-1]) != np.signbit(y[1:])
    )[0]

    if sign_changes.size == 0:
        return float("nan")

    i = int(sign_changes[0])

    r0 = r[i]
    r1 = r[i + 1]
    y0 = y[i]
    y1 = y[i + 1]

    if y1 == y0:
        r_zero = 0.5 * (r0 + r1)
    else:
        fraction = -y0 / (y1 - y0)
        fraction = np.clip(fraction, 0.0, 1.0)
        r_zero = r0 + fraction * (r1 - r0)

    return float(r_zero - r_minus)


def plot_spin_comparison(
    spins: Sequence[float] = (0.50, 0.90, 0.99, 0.999),
    omega: float = 0.80,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
    theta: float = np.pi / 4.0,
    output_plot: str | Path = "kerr_accessibility_profiles.png",
    output_csv: str | Path | None = None,
    r_star_min: float = -30.0,
    base_points: int = 6000,
) -> List[AccessibilityPoint]:
    """
    Génère les profils comparatifs et retourne les diagnostics par spin.
    """
    if not spins:
        raise ValueError("La liste des spins ne peut pas être vide.")

    if mu < 0.0:
        raise ValueError("mu doit être >= 0.")

    spins = sorted(float(s) for s in spins)

    for spin in spins:
        if not (0.0 <= spin < 1.0):
            raise ValueError(
                f"Chaque spin doit satisfaire 0 <= a/M < 1 "
                f"(reçu {spin})."
            )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 9),
        sharex=True,
    )

    title_mu = f", μ = {mu:.2f}" if mu > 0.0 else ""

    fig.suptitle(
        f"Sonde Quantique de Madelung-Bohm dans Kerr\n"
        f"(M = 1, ω = {omega}, ℓ = {l}, m = {m}, "
        f"θ = π/4{title_mu})",
        fontsize=13,
    )

    results: List[AccessibilityPoint] = []

    for spin in spins:
        params = KerrParameters(
            M=1.0,
            a=spin,
        )

        kappa_minus = max(
            params.kappa_minus,
            1e-6,
        )

        r_star_upper = min(
            80.0,
            max(30.0, 3.0 / kappa_minus),
        )

        n_points = max(
            20,
            int(
                base_points
                * (1.0 + 0.8 * (spin - 0.5))
            ),
        )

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

        Q_m2, omega_sq = compute_conformal_factor_profile(
            res,
            theta=theta,
        )

        dist = res.r_grid - params.r_minus

        valid_dist = (
            np.isfinite(dist)
            & (dist > 0.0)
            & np.isfinite(Q_m2)
            & np.isfinite(omega_sq)
        )

        if np.count_nonzero(valid_dist) < 2:
            raise RuntimeError(
                f"Pas assez de points valides pour a/M={spin}."
            )

        max_q = float(
            np.max(np.abs(Q_m2[valid_dist]))
        )

        n_zeros = _count_zeros(
            omega_sq[valid_dist]
        )

        first_off = _first_turning_offset(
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

        ratio_text = (
            f"{res.reflection_ratio:.5f}"
            if np.isfinite(res.reflection_ratio)
            else "N/A"
        )

        print(
            f"a/M = {spin:.4f}  |  "
            f"k₋ = {res.k_minus:+.5f}  |  "
            f"max|Q|/m² = {max_q:.3e}  |  "
            f"zéros(Ω²) = {n_zeros:2d}  |  "
            f"1er rebroussement (r-r₋) = {first_off:.3e}  |  "
            f"|A_out/A_in| = {ratio_text}"
        )

        label = (
            f"a/M = {spin:.3f}  |  "
            f"k₋ = {res.k_minus:+.4f}"
        )

        axes[0].loglog(
            dist[valid_dist],
            np.abs(Q_m2[valid_dist]),
            lw=1.7,
            label=label,
        )

        axes[1].semilogx(
            dist[valid_dist],
            np.clip(
                omega_sq[valid_dist],
                -50.0,
                50.0,
            ),
            lw=1.5,
            label=label,
        )

    axes[0].set_ylabel(
        r"$|Q(r,\theta)|/m^2$"
    )
    axes[0].set_title(
        "Amplification du potentiel quantique "
        "à l'approche de l'horizon de Cauchy $r_-$"
    )
    axes[0].grid(
        True,
        which="both",
        ls="--",
        alpha=0.45,
    )
    axes[0].legend(
        fontsize=8,
        loc="best",
    )

    axes[1].axhline(
        0.0,
        lw=1.1,
        ls=":",
    )
    axes[1].set_ylabel(
        r"$\Omega^2(r,\theta)$ "
        "(borné à ±50)"
    )
    axes[1].set_xlabel(
        r"Distance radiale à l'horizon interne "
        r"$(r-r_-)$"
    )
    axes[1].set_title(
        r"Oscillations de signature et surfaces "
        r"$\Omega^2=0$"
    )
    axes[1].grid(
        True,
        which="both",
        ls="--",
        alpha=0.45,
    )

    plt.tight_layout()

    output_plot = Path(output_plot)

    plt.savefig(
        output_plot,
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(
        f"\nFigure sauvegardée → "
        f"{output_plot.resolve()}"
    )

    if output_csv is not None:
        path = Path(output_csv)

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    f.name
                    for f in fields(AccessibilityPoint)
                ],
            )
            writer.writeheader()

            for point in results:
                writer.writerow(asdict(point))

        print(
            f"Diagnostics sauvegardés → "
            f"{path.resolve()}"
        )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare l'accessibilité quantique "
            "(Q et Ω²) près de r_- pour "
            "différents spins."
        )
    )

    parser.add_argument(
        "--spins",
        type=float,
        nargs="+",
        default=[0.50, 0.90, 0.99, 0.999],
        help="Liste des spins a/M à comparer",
    )

    parser.add_argument(
        "--omega",
        type=float,
        default=0.80,
    )

    parser.add_argument(
        "--l",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--m",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--mu",
        type=float,
        default=0.0,
        help="Masse du champ (0 = sans masse)",
    )

    parser.add_argument(
        "--theta",
        type=float,
        default=np.pi / 4.0,
        help="Angle polaire en radians",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="kerr_accessibility_profiles.png",
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Fichier CSV des diagnostics",
    )

    parser.add_argument(
        "--r-star-min",
        type=float,
        default=-30.0,
    )

    parser.add_argument(
        "--points",
        type=int,
        default=6000,
        help="Nombre de points de base",
    )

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
    )
