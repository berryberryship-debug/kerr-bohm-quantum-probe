"""
plot_accessibility.py
---------------------
Compare l'enveloppe du potentiel quantique |Q|/m² et le facteur conforme Ω²
à l'approche de l'horizon de Cauchy r_- pour différents spins a/M.

Version améliorée : CLI, diagnostic chiffré, gestion des spins extrêmes,
support optionnel de μ > 0, export des données.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kerr_radial import KerrParameters
from integrate_modes import integrate_carter_radial, compute_conformal_factor_profile


@dataclass(frozen=True)
class AccessibilityPoint:
    """Résumé diagnostique pour un spin donné."""
    spin: float
    k_minus: float
    max_abs_Q_over_m2: float
    n_zeros_omega_sq: int
    first_turning_offset: float   # r - r_- du premier zéro de Ω²
    reflection_ratio: float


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
    Génère la figure comparative et retourne les diagnostics par spin.
    """
    spins = sorted(spins)
    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    title_mu = f", μ = {mu:.2f}" if mu > 0 else ""
    fig.suptitle(
        f"Sonde Quantique de Madelung-Bohm dans Kerr\n"
        f"(M = 1, ω = {omega}, ℓ = {l}, m = {m}, θ = π/4{title_mu})",
        fontsize=13,
    )

    results: List[AccessibilityPoint] = []
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(spins)))

    for spin, color in zip(spins, colors):
        params = KerrParameters(M=1.0, a=spin)

        # Domaine radial adaptatif près de r_- (surtout important en extrémalité)
        # kappa_minus devient petit → on pousse plus loin en r*
        kappa = max(params.kappa_minus, 1e-6)
        r_star_upper = min(80.0, max(30.0, 3.0 / kappa))
        n_points = int(base_points * (1.0 + 0.8 * (spin - 0.5)))  # plus de points si spin élevé

        res = integrate_carter_radial(
            params=params,
            omega=float(omega),
            l=l,
            m=m,
            mu=mu,                          # support de la masse
            r_star_min=r_star_min,
            r_star_max=r_star_upper,
            num_points=n_points,
        )

        Q_m2, omega_sq = compute_conformal_factor_profile(res, theta=theta)
        dist = res.r_grid - params.r_minus

        # Diagnostics
        max_q = float(np.max(np.abs(Q_m2)))
        n_zeros = _count_zeros(omega_sq)
        first_off = _first_turning_offset(res.r_grid, omega_sq, params.r_minus)

        point = AccessibilityPoint(
            spin=float(spin),
            k_minus=float(res.k_minus),
            max_abs_Q_over_m2=max_q,
            n_zeros_omega_sq=n_zeros,
            first_turning_offset=first_off,
            reflection_ratio=float(res.reflection_ratio),
        )
        results.append(point)

        label = (
            f"a/M = {spin:.3f}  |  k₋ = {res.k_minus:+.4f}  |  "
            f"max|Q| = {max_q:.2e}"
        )

        axes[0].loglog(dist, np.abs(Q_m2), lw=1.7, color=color, label=label)
        axes[1].semilogx(
            dist, np.clip(omega_sq, -50.0, 50.0),
            lw=1.5, color=color, label=label
        )

        print(
            f"a/M = {spin:.4f}  |  k₋ = {res.k_minus:+.5f}  |  "
            f"max|Q|/m² = {max_q:.3e}  |  zéros(Ω²) = {n_zeros:2d}  |  "
            f"1er rebroussement (r−r₋) = {first_off:.3e}"
        )

    # Mise en forme
    axes[0].set_ylabel(r"\( |Q(r,\theta)| / m^2 \)")
    axes[0].set_title("Amplification du potentiel quantique à l'approche de l'horizon de Cauchy \( r_- \)")
    axes[0].grid(True, which="both", ls="--", alpha=0.45)
    axes[0].legend(fontsize=8, loc="best")

    axes[1].axhline(0.0, color="black", lw=1.1, ls=":")
    axes[1].set_ylabel(r"\( \Omega^2(r,\theta) \) (borné \( \pm 50 \))")
    axes[1].set_xlabel(r"Distance radiale à l'horizon interne \( (r - r_-) \)")
    axes[1].set_title("Oscillations de signature et surfaces de rebroussement bohmien (\( \Omega^2 = 0 \))")
    axes[1].grid(True, which="both", ls="--", alpha=0.45)

    plt.tight_layout()
    output_plot = Path(output_plot)
    plt.savefig(output_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure sauvegardée → {output_plot.resolve()}")

    # Export CSV optionnel
    if output_csv is not None:
        import csv
        path = Path(output_csv)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
            writer.writeheader()
            for p in results:
                writer.writerow(asdict(p))
        print(f"Diagnostics sauvegardés → {path.resolve()}")

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare l'accessibilité quantique (Q et Ω²) près de r_- pour différents spins."
    )
    parser.add_argument(
        "--spins", type=float, nargs="+",
        default=[0.50, 0.90, 0.99, 0.999],
        help="Liste des spins a/M à comparer"
    )
    parser.add_argument("--omega", type=float, default=0.80)
    parser.add_argument("--l", type=int, default=1)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--mu", type=float, default=0.0, help="Masse du champ (0 = massless)")
    parser.add_argument("--output", type=str, default="kerr_accessibility_profiles.png")
    parser.add_argument("--csv", type=str, default=None, help="Fichier CSV des diagnostics")
    parser.add_argument("--r-star-min", type=float, default=-30.0)
    parser.add_argument("--points", type=int, default=6000, help="Nombre de points de base")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_spin_comparison(
        spins=args.spins,
        omega=args.omega,
        l=args.l,
        m=args.m,
        mu=args.mu,
        output_plot=args.output,
        output_csv=args.csv,
        r_star_min=args.r_star_min,
        base_points=args.points,
    )
