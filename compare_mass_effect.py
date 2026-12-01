"""
compare_mass_effect.py
----------------------
Comparaison inter-horizons (r_- < r < r_+) entre un champ scalaire sans masse
(μ = 0) et des champs massifs (μ > 0) dans la métrique de Kerr.

Diagnostics :
  - invariance de la fréquence critique k_- = ω - m Ω_H^-,
  - modification de la rétrodiffusion interne |A_out/A_in|,
  - déplacement des premiers zéros de Ω²,
  - amplification maximale observée de |Q|/m²,
  - dépendance de la constante de séparation de Carter à μ.

La masse μ modifie le potentiel radial et la séparation angulaire,
mais ne modifie pas directement Ω_H^- ; par conséquent k_- reste
indépendant de μ à paramètres M, a, ω et m fixés.

Le script mesure cet effet numériquement. Il ne présume pas à l'avance
que μ augmente ou diminue la barrière conforme : cette tendance doit
être déterminée par les résultats.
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

from integrate_modes import (
    compute_conformal_factor_profile,
    integrate_carter_radial,
)
from kerr_radial import (
    KerrParameters,
    carter_separation_constant,
)


@dataclass(frozen=True)
class MassComparisonRow:
    """Résultats numériques pour une valeur de masse μ."""

    mu: float
    oblateness_c2: float
    lambda_carter: float
    k_minus: float
    reflection_ratio: float
    n_zeros_omega_sq: int
    first_turning_radius_offset: float
    max_abs_Q_over_m2: float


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
    Localise le premier zéro de Ω² par interpolation linéaire
    entre les deux points qui l'encadrent.
    """
    r = np.asarray(r_grid, dtype=float)
    y = np.asarray(omega_sq, dtype=float)

    valid = np.isfinite(r) & np.isfinite(y)

    if np.count_nonzero(valid) < 2:
        return float("nan")

    r = r[valid]
    y = y[valid]

    changes = np.where(
        np.signbit(y[:-1]) != np.signbit(y[1:])
    )[0]

    if changes.size == 0:
        return float("nan")

    i = int(changes[0])

    r0 = r[i]
    r1 = r[i + 1]
    y0 = y[i]
    y1 = y[i + 1]

    if y1 == y0:
        r_zero = 0.5 * (r0 + r1)
    else:
        fraction = -y0 / (y1 - y0)
        fraction = np.clip(
            fraction,
            0.0,
            1.0,
        )
        r_zero = r0 + fraction * (r1 - r0)

    return float(r_zero - r_minus)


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
    output_plot: str | Path = "kerr_mass_comparison.png",
    output_csv: str | Path | None = None,
    verbose: bool = True,
) -> List[MassComparisonRow]:
    """
    Compare l'effet de différentes masses μ sur la barrière
    conforme inter-horizons.
    """
    if not (0.0 <= spin < 1.0):
        raise ValueError(
            "spin doit satisfaire 0 <= spin < 1."
        )

    if not masses:
        raise ValueError(
            "La liste des masses ne peut pas être vide."
        )

    masses = sorted(float(mu) for mu in masses)

    if any(mu < 0.0 for mu in masses):
        raise ValueError(
            "Toutes les masses doivent satisfaire μ >= 0."
        )

    params = KerrParameters(
        M=1.0,
        a=spin,
    )

    rows: List[MassComparisonRow] = []

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 9),
        sharex=True,
    )

    fig.suptitle(
        f"Effet de la masse μ sur la barrière de Bohm "
        f"inter-horizons\n"
        f"(a/M = {spin:.3f}, ω = {omega:.3f}, "
        f"ℓ = {l}, m = {m}, θ = π/4)",
        fontsize=13,
    )

    if verbose:
        print(
            "=== Comparaison μ = 0 vs μ > 0 ==="
        )
        print(
            f"    a/M = {spin:.4f}  |  "
            f"r_- = {params.r_minus:.5f}  |  "
            f"Ω_H^- = {params.omega_H_minus:.5f}  |  "
            f"ω = {omega:.4f}"
        )
        print(
            "    k_- est indépendant de μ "
            "à M, a, ω et m fixés."
        )
        print("-" * 110)

    for mu in masses:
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

        Q_m2, omega_sq = compute_conformal_factor_profile(
            res,
            theta=theta,
        )

        c2 = (
            params.a**2
            * (omega**2 - mu**2)
        )

        lam = carter_separation_constant(
            l,
            m,
            params.a,
            omega,
            float(mu),
        )

        n_zeros = _count_zeros(
            omega_sq
        )

        max_q = float(
            np.max(np.abs(Q_m2))
        )

        first_offset = _first_turning_offset(
            res.r_grid,
            omega_sq,
            params.r_minus,
        )

        row = MassComparisonRow(
            mu=float(mu),
            oblateness_c2=float(c2),
            lambda_carter=float(lam),
            k_minus=float(res.k_minus),
            reflection_ratio=float(res.reflection_ratio),
            n_zeros_omega_sq=n_zeros,
            first_turning_radius_offset=first_offset,
            max_abs_Q_over_m2=max_q,
        )

        rows.append(row)

        ratio_text = (
            f"{res.reflection_ratio:.5f}"
            if np.isfinite(res.reflection_ratio)
            else "N/A"
        )

        if verbose:
            print(
                f"μ = {mu:5.2f}  |  "
                f"c² = {c2:+7.3f}  |  "
                f"λ = {lam:7.3f}  |  "
                f"k₋ = {res.k_minus:+.5f}  |  "
                f"|A_out/A_in| = {ratio_text:>8}  |  "
                f"zéros(Ω²) = {n_zeros:2d}  |  "
                f"1er rebroussement = "
                f"{first_offset:.3e}  |  "
                f"max|Q|/m² = {max_q:.3e}"
            )

        dist = (
            res.r_grid - params.r_minus
        )

        valid_dist = (
            np.isfinite(dist)
            & (dist > 0.0)
            & np.isfinite(Q_m2)
            & np.isfinite(omega_sq)
        )

        if np.count_nonzero(valid_dist) < 2:
            raise RuntimeError(
                f"Pas assez de points valides "
                f"pour μ={mu}."
            )

        ratio_label = (
            f"{res.reflection_ratio:.4f}"
            if np.isfinite(res.reflection_ratio)
            else "N/A"
        )

        label = (
            f"μ = {mu:.2f}  |  "
            f"|A_out/A_in| = {ratio_label}"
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
                -40.0,
                40.0,
            ),
            lw=1.5,
            label=label,
        )

    axes[0].set_ylabel(
        r"$|Q(r,\theta)|/m^2$"
    )
    axes[0].set_title(
        "Enveloppe du potentiel quantique "
        "à l'approche de $r_-$"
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
        lw=1.15,
        ls=":",
    )

    axes[1].set_ylabel(
        r"$\Omega^2(r,\theta)$ "
        "(borné à ±40)"
    )

    axes[1].set_xlabel(
        r"Distance à l'horizon interne "
        r"$(r-r_-)$"
    )

    axes[1].set_title(
        r"Déplacement des surfaces "
        r"$\Omega^2=0$ selon $\mu$"
    )

    axes[1].grid(
        True,
        which="both",
        ls="--",
        alpha=0.45,
    )

    plt.tight_layout()

    output_plot = Path(
        output_plot
    )

    plt.savefig(
        output_plot,
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)

    if verbose:
        print("-" * 110)
        _print_summary(
            rows,
            params,
        )
        print(
            f"Figure sauvegardée → "
            f"{output_plot.resolve()}"
        )

    if output_csv is not None:
        path = Path(
            output_csv
        )

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    f.name
                    for f in fields(MassComparisonRow)
                ],
            )

            writer.writeheader()

            for row in rows:
                writer.writerow(
                    asdict(row)
                )

        if verbose:
            print(
                f"Résultats CSV → "
                f"{path.resolve()}"
            )

    return rows


def _print_summary(
    rows: Sequence[MassComparisonRow],
    params: KerrParameters,
) -> None:
    """Résumé descriptif des tendances effectivement mesurées."""

    if not rows:
        print("Aucune donnée.")
        return

    print("\nRésumé des tendances mesurées :")

    k_values = [
        row.k_minus
        for row in rows
    ]

    k_span = (
        max(k_values) - min(k_values)
    )

    print(
        f"  • k₋ : "
        f"{min(k_values):+.5f} → "
        f"{max(k_values):+.5f}"
        f"   (étendue = {k_span:.3e})"
    )

    ratios = [
        row.reflection_ratio
        for row in rows
        if np.isfinite(row.reflection_ratio)
    ]

    if ratios:
        print(
            f"  • |A_out/A_in| : "
            f"{min(ratios):.4f} → "
            f"{max(ratios):.4f}"
        )
    else:
        print(
            "  • |A_out/A_in| : "
            "aucun rapport fini"
        )

    zeros = [
        row.n_zeros_omega_sq
        for row in rows
    ]

    print(
        f"  • Nombre de zéros de Ω² : "
        f"{min(zeros)} → {max(zeros)}"
    )

    offsets = [
        row.first_turning_radius_offset
        for row in rows
        if np.isfinite(
            row.first_turning_radius_offset
        )
    ]

    if offsets:
        print(
            f"  • Premier rebroussement "
            f"(r-r₋) : "
            f"{min(offsets):.3e} → "
            f"{max(offsets):.3e}"
        )
    else:
        print(
            "  • Aucun zéro de Ω² détecté "
            "dans la fenêtre."
        )

    maxqs = [
        row.max_abs_Q_over_m2
        for row in rows
    ]

    print(
        f"  • max|Q|/m² : "
        f"{min(maxqs):.3e} → "
        f"{max(maxqs):.3e}"
    )

    print(
        "  • Ω_H^- : "
        f"{params.omega_H_minus:.8f} "
        "(indépendant de μ)"
    )

    print(
        "  • Conclusion du script : "
        "la comparaison mesure l'effet de μ sur "
        "les observables numériques ; elle ne "
        "suppose pas le sens de cet effet."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare l'effet d'une masse scalaire "
            "μ > 0 sur la barrière conforme "
            "inter-horizons."
        )
    )

    parser.add_argument(
        "--spin",
        type=float,
        default=0.85,
        help="Paramètre de spin a/M",
    )

    parser.add_argument(
        "--omega",
        type=float,
        default=0.80,
        help="Fréquence de l'onde ω",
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
        "--masses",
        type=float,
        nargs="+",
        default=[0.0, 0.3, 0.6, 0.9],
        help="Liste des masses μ à comparer",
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
        default="kerr_mass_comparison.png",
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Fichier CSV de sortie",
    )

    parser.add_argument(
        "--r-star-min",
        type=float,
        default=-25.0,
    )

    parser.add_argument(
        "--r-star-max",
        type=float,
        default=35.0,
    )

    parser.add_argument(
        "--points",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
    )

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
