"""
compare_mass_effect.py
----------------------
Comparaison inter-horizons (r_- < r < r_+) entre un champ scalaire sans masse (μ = 0)
et des champs massifs (μ > 0) dans la métrique de Kerr :

  - invariance de la fréquence critique de résonance k_- = ω - m·Ω_H^-,
  - modification de la rétrodiffusion interne |A_out / A_in|,
  - déplacement des surfaces nulles de retournement bohmien (Ω² = 0),
  - amplification du potentiel quantique Q.

Version améliorée : diagnostics enrichis, export CSV, résumé, figure plus claire.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kerr_radial import KerrParameters, carter_separation_constant
from integrate_modes import integrate_carter_radial, compute_conformal_factor_profile


@dataclass(frozen=True)
class MassComparisonRow:
    mu: float
    oblateness_c2: float
    lambda_carter: float
    k_minus: float
    reflection_ratio: float
    n_zeros_omega_sq: int
    first_turning_radius_offset: float
    max_abs_Q_over_m2: float


def _count_zeros(arr: np.ndarray, atol: float = 1e-12) -> int:
    clean = np.where(np.abs(arr) < atol, 0.0, arr)
    signs = np.sign(clean)
    nonzero = signs[signs != 0]
    if len(nonzero) < 2:
        return 0
    return int(np.sum(np.diff(nonzero) != 0))


def _first_turning_offset(r_grid: np.ndarray, omega_sq: np.ndarray, r_minus: float) -> float:
    sign_changes = np.where(np.diff(np.sign(omega_sq)) != 0)[0]
    if len(sign_changes) == 0:
        return float("nan")
    return float(r_grid[sign_changes[0]] - r_minus)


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
    Compare l'effet de différentes masses μ sur la barrière conforme inter-horizons.
    """
    params = KerrParameters(M=1.0, a=spin)
    rows: List[MassComparisonRow] = []

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(
        f"Effet de la masse μ sur la barrière de Bohm inter-horizons\n"
        f"(a/M = {spin:.3f}, ω = {omega:.3f}, ℓ = {l}, m = {m}, θ = π/4)",
        fontsize=13,
    )

    if verbose:
        print(
            f"=== Comparaison μ = 0 vs μ > 0 ===\n"
            f"    a/M = {spin:.4f}  |  r_- = {params.r_minus:.5f}  |  "
            f"Ω_H^- = {params.omega_H_minus:.5f}  |  ω = {omega:.4f}"
        )
        print("-" * 110)

    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(masses)))

    for mu, color in zip(masses, colors):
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

        c2 = (params.a ** 2) * (omega ** 2 - mu ** 2)
        lam = carter_separation_constant(l, m, params.a, omega, float(mu))
        n_zeros = _count_zeros(omega_sq)
        max_q = float(np.max(np.abs(Q_m2)))
        first_offset = _first_turning_offset(res.r_grid, omega_sq, params.r_minus)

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

        if verbose:
            print(
                f"μ = {mu:5.2f}  |  c² = {c2:+7.3f}  |  λ = {lam:7.3f}  |  "
                f"k₋ = {res.k_minus:+.5f}  |  |A_out/A_in| = {res.reflection_ratio:.5f}  |  "
                f"zéros(Ω²) = {n_zeros:2d}  |  1er rebroussement = {first_offset:.3e}"
            )

        dist = res.r_grid - params.r_minus
        label = (
            f"μ = {mu:.2f}   |A_out/A_in| = {res.reflection_ratio:.4f}   "
            f"max|Q| = {max_q:.2e}"
        )
        axes[0].loglog(dist, np.abs(Q_m2), lw=1.7, color=color, label=label)
        axes[1].semilogx(
            dist, np.clip(omega_sq, -40.0, 40.0),
            lw=1.5, color=color, label=label
        )

    # Mise en forme des axes
    axes[0].set_ylabel(r"\( |Q(r,\theta)| / m^2 \)")
    axes[0].set_title("Enveloppe du potentiel quantique à l'approche de \( r_- \)")
    axes[0].grid(True, which="both", ls="--", alpha=0.45)
    axes[0].legend(fontsize=8, loc="best")

    axes[1].axhline(0.0, color="black", lw=1.15, ls=":")
    axes[1].set_ylabel(r"\( \Omega^2(r,\theta) \) (borné \( \pm 40 \))")
    axes[1].set_xlabel(r"Distance à l'horizon interne \( (r - r_-) \)")
    axes[1].set_title(r"Déplacement des surfaces nulles de Bohm (\( \Omega^2 = 0 \)) selon \( \mu \)")
    axes[1].grid(True, which="both", ls="--", alpha=0.45)

    plt.tight_layout()
    output_plot = Path(output_plot)
    plt.savefig(output_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print("-" * 110)
        _print_summary(rows, params)
        print(f"Figure sauvegardée → {output_plot.resolve()}")

    if output_csv is not None:
        path = Path(output_csv)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[f.name for f in fields(MassComparisonRow)])
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))
        if verbose:
            print(f"Résultats CSV → {path.resolve()}")

    return rows


def _print_summary(rows: Sequence[MassComparisonRow], params: KerrParameters) -> None:
    """Résumé des tendances observées."""
    print("\nRésumé des tendances :")
    print(f"  • k₋ reste quasi invariant (attendu) : "
          f"{min(r.k_minus for r in rows):+.5f} → {max(r.k_minus for r in rows):+.5f}")
    
    ratios = [r.reflection_ratio for r in rows]
    print(f"  • |A_out/A_in| : {min(ratios):.4f} → {max(ratios):.4f}")
    
    zeros = [r.n_zeros_omega_sq for r in rows]
    print(f"  • Nombre de zéros de Ω² : {min(zeros)} → {max(zeros)}")
    
    offsets = [r.first_turning_radius_offset for r in rows if not np.isnan(r.first_turning_radius_offset)]
    if offsets:
        print(f"  • Premier rebroussement (r−r₋) : {min(offsets):.3e} → {max(offsets):.3e}")
    else:
        print("  • Aucun zéro de Ω² détecté dans la fenêtre.")
    
    maxqs = [r.max_abs_Q_over_m2 for r in rows]
    print(f"  • max|Q|/m² : {min(maxqs):.3e} → {max(maxqs):.3e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare l'effet d'une masse scalaire μ > 0 sur la barrière conforme inter-horizons."
    )
    parser.add_argument("--spin", type=float, default=0.85, help="Paramètre de spin a/M")
    parser.add_argument("--omega", type=float, default=0.80, help="Fréquence de l'onde ω")
    parser.add_argument("--l", type=int, default=1)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument(
        "--masses", type=float, nargs="+",
        default=[0.0, 0.3, 0.6, 0.9],
        help="Liste des masses μ à comparer"
    )
    parser.add_argument("--theta", type=float, default=np.pi/4, help="Angle polaire (radians)")
    parser.add_argument("--output", type=str, default="kerr_mass_comparison.png")
    parser.add_argument("--csv", type=str, default=None, help="Fichier CSV de sortie")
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
