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
    """Résultats numériques pour une valeur de masse μ."""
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
    output_plot: str | Path = "kerr_mass_comparison.png",
    output_csv: str | Path | None = None,
    verbose: bool = True,
) -> List[MassComparisonRow]:
    """Compare l'effet de différentes masses μ sur la barrière conforme."""
    if not (0.0 <= spin < 1.0):
        raise ValueError("spin doit satisfaire 0 <= spin < 1.")
    if not masses:
        raise ValueError("La liste des masses ne peut pas être vide.")

    masses = sorted(float(mu) for mu in masses)
    if any(mu < 0.0 for mu in masses):
        raise ValueError("Toutes les masses doivent satisfaire μ >= 0.")

    params = KerrParameters(M=1.0, a=spin)
    rows: List[MassComparisonRow] = []

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(
        f"Effet de la masse μ sur la barrière quantique inter-horizons\n"
        f"(a/M = {spin:.3f}, ω = {omega:.3f}, ℓ = {l}, m = {m}, θ = π/4)",
        fontsize=13,
    )

    if verbose:
        print("=== Comparaison μ = 0 vs μ > 0 ===")
        print(
            f"    a/M = {spin:.4f}  |  "
            f"r_- = {params.r_minus:.5f}  |  "
            f"Ω_H^- = {params.omega_H_minus:.5f}  |  "
            f"ω = {omega:.4f}"
        )
        print("    k_- est rigoureusement indépendant de μ.")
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

        Q_m2, omega_sq = compute_conformal_factor_profile(res, theta=theta)
        c2 = (params.a**2) * (omega**2 - mu**2)
        lam = carter_separation_constant(l, m, params.a, omega, float(mu))

        dist = res.r_grid - params.r_minus
        valid_dist = (
            np.isfinite(dist)
            & (dist > 0.0)
            & np.isfinite(Q_m2)
            & np.isfinite(omega_sq)
        )

        if np.count_nonzero(valid_dist) < 2:
            raise RuntimeError(f"Pas assez de points valides pour μ={mu}.")

        n_zeros = count_sign_changes(omega_sq[valid_dist])
        max_q = float(np.max(np.abs(Q_m2[valid_dist])))
        first_offset = locate_first_zero_offset(
            res.r_grid[valid_dist],
            omega_sq[valid_dist],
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

        ratio_text = f"{res.reflection_ratio:.5f}" if np.isfinite(res.reflection_ratio) else "N/A"
        if verbose:
            print(
                f"μ = {mu:5.2f}  |  c² = {c2:+7.3f}  |  λ = {lam:7.3f}  |  "
                f"k₋ = {res.k_minus:+.5f}  |  |A_out/A_in| = {ratio_text:>8}  |  "
                f"zéros(Ω²) = {n_zeros:2d}  |  1er rebroussement = {first_offset:.3e}  |  "
                f"max|Q|/m² = {max_q:.3e}"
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

    axes[1].axhline(0.0, lw=1.15, ls=":")
    axes[1].set_ylabel(r"$\Omega^2(r,\theta)$ (borné à ±40)")
    axes[1].set_xlabel(r"Distance radiale à l'horizon interne $(r - r_-)$")
    axes[1].set_title(r"Déplacement des surfaces $\Omega^2 = 0$ selon $\mu$")
    axes[1].grid(True, which="both", ls="--", alpha=0.45)

    plt.tight_layout()
    output_plot = Path(output_plot)
    plt.savefig(output_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)

    if output_csv is not None:
        path = Path(output_csv)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[f.name for f in fields(MassComparisonRow)],
            )
            writer.writeheader()
            for r_item in rows:
                writer.writerow(asdict(r_item))

        if verbose:
            print(f"Résultats CSV sauvegardés → {path.resolve()}")

    if verbose:
        print(f"Figure sauvegardée → {output_plot.resolve()}")

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comparaison scalaire sans masse vs massif dans Kerr.")
    parser.add_argument("--spin", type=float, default=0.85)
    parser.add_argument("--omega", type=float, default=0.80)
    parser.add_argument("--l", type=int, default=1)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--masses", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.9])
    parser.add_argument("--theta", type=float, default=np.pi / 4.0)
    parser.add_argument("--output", type=str, default="kerr_mass_comparison.png")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--r-star-min", type=float, default=-25.0)
    parser.add_argument("--r-star-max", type=float, default=35.0)
    parser.add_argument("--points", type=int, default=5000)
    parser.add_argument("--quiet", action="store_true")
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
