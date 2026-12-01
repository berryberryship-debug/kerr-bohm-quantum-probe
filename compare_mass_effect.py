"""
compare_mass_effect.py
----------------------
Comparaison inter-horizons (r_- < r < r_+) entre un champ scalaire sans masse (mu = 0)
et des champs massifs (mu > 0) dans la métrique de Kerr :
  - invariance de la fréquence critique de résonance k_- = omega - m * Omega_H^-,
  - modification de la rétrodiffusion interne |A_out / A_in|,
  - déplacement des surfaces nulles de retournement bohmien (Omega^2 = 0).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence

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


def compare_mass_regimes(
    spin: float = 0.85,
    omega: float = 0.80,
    l: int = 1,
    m: int = 1,
    masses: Sequence[float] = (0.0, 0.3, 0.6, 0.9),
    theta: float = np.pi / 4.0,
    r_star_min: float = -25.0,
    r_star_max: float = 30.0,
    num_points: int = 4000,
    output_plot: str = "kerr_mass_comparison.png",
) -> list[MassComparisonRow]:
    params = KerrParameters(M=1.0, a=spin)
    rows: list[MassComparisonRow] = []

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(
        f"Effet de la masse du champ μ sur la barrière de Bohm (a/M={spin}, ω={omega}, θ=π/4)",
        fontsize=12,
    )

    print(
        f"=== Comparaison μ = 0 vs μ > 0 (a/M = {spin:.3f}, r_- = {params.r_minus:.4f}, "
        f"ω = {omega:.3f}, Ω_H^- = {params.omega_H_minus:.4f}) ==="
    )
    print("-" * 105)

    for mu in masses:
        res = integrate_carter_radial(
            params=params,
            omega=omega,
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
        n_zeros = _count_zeros(omega_sq)
        max_q = float(np.max(np.abs(Q_m2)))

        # Premier point de rebroussement extérieur (r - r_-) où Omega^2 s'annule
        sign_changes = np.where(np.diff(np.sign(omega_sq)) != 0)[0]
        if len(sign_changes) > 0:
            first_offset = float(res.r_grid[sign_changes[0]] - params.r_minus)
        else:
            first_offset = float("nan")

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

        print(
            f"μ = {mu:4.2f} | c² = {c2:+6.3f} | λ = {lam:6.3f} | "
            f"k_- = {res.k_minus:+.5f} | |A_out/A_in| = {res.reflection_ratio:.5f} | "
            f"Zéros(Ω²) = {n_zeros:2d} | 1er rebond (r-r_-) = {first_offset:.3e}"
        )

        dist_horizon = res.r_grid - params.r_minus
        label = f"μ = {mu:.2f} (|A_out/A_in| = {res.reflection_ratio:.4f})"
        axes[0].loglog(dist_horizon, np.abs(Q_m2), lw=1.6, label=label)
        axes[1].semilogx(dist_horizon, np.clip(omega_sq, -40.0, 40.0), lw=1.4, label=label)

    axes[0].set_ylabel("|Q(r, θ)| / m²")
    axes[0].set_title("Enveloppe du potentiel quantique à l'approche de r_-")
    axes[0].grid(True, which="both", ls="--", alpha=0.5)
    axes[0].legend()

    axes[1].axhline(0.0, color="black", lw=1.1, ls=":")
    axes[1].set_ylabel("Ω²(r, θ) (borné ±40)")
    axes[1].set_xlabel("Distance à l'horizon interne (r - r_-)")
    axes[1].set_title("Déplacement des surfaces nulles de Bohm (Ω² = 0) selon μ")
    axes[1].grid(True, which="both", ls="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_plot, dpi=200)
    plt.close(fig)
    print("-" * 105)
    print(f"Figure sauvegardée -> {output_plot}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare l'effet d'une masse scalaire μ > 0 sur la barrière conforme inter-horizons."
    )
    parser.add_argument("--spin", type=float, default=0.85, help="Paramètre de spin a/M")
    parser.add_argument("--omega", type=float, default=0.80, help="Fréquence de l'onde ω")
    parser.add_argument("--l", type=int, default=1, help="Nombre multipolaire ℓ")
    parser.add_argument("--m", type=int, default=1, help="Nombre azimutal m")
    parser.add_argument(
        "--masses",
        type=float,
        nargs="+",
        default=[0.0, 0.3, 0.6, 0.9],
        help="Liste des masses μ à comparer",
    )
    parser.add_argument("--output", type=str, default="kerr_mass_comparison.png", help="Fichier PNG de sortie")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compare_mass_regimes(
        spin=args.spin,
        omega=args.omega,
        l=args.l,
        m=args.m,
        masses=args.masses,
        output_plot=args.output,
    )
