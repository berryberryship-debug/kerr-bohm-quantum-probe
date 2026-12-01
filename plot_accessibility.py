"""
plot_accessibility.py
---------------------
Génère la comparaison graphique de l'enveloppe du potentiel quantique Q(r)/m^2
et du facteur conforme Omega^2(r, theta) pour différents spins a/M.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kerr_radial import KerrParameters
from integrate_modes import integrate_carter_radial, compute_conformal_factor_profile


def plot_spin_comparison(
    spins=(0.500, 0.900, 0.990, 0.999),
    omega: float = 0.8,
    theta: float = np.pi / 4.0,
    output_file: str = "kerr_accessibility_profiles.png",
):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(
        f"Sonde Quantique de Madelung-Bohm dans Kerr (M=1, ω={omega}, θ=π/4)",
        fontsize=13,
    )

    for spin in spins:
        params = KerrParameters(M=1.0, a=spin)
        r_star_upper = min(60.0, max(25.0, 2.5 / params.kappa_minus))
        res = integrate_carter_radial(
            params=params,
            omega=omega,
            l=1,
            m=1,
            r_star_min=-25.0,
            r_star_max=r_star_upper,
            num_points=5000,
        )
        Q_m2, omega_sq = compute_conformal_factor_profile(res, theta=theta)
        dist_horizon = res.r_grid - params.r_minus

        label = f"a/M = {spin:.3f} (k_- = {res.k_minus:+.4f})"
        axes[0].loglog(dist_horizon, np.abs(Q_m2), lw=1.6, label=label)
        axes[1].semilogx(dist_horizon, np.clip(omega_sq, -50.0, 50.0), lw=1.4, label=label)

    axes[0].set_ylabel("|Q(r, θ)| / m²")
    axes[0].set_title(
        "Amplification du potentiel quantique à l'approche de l'horizon de Cauchy r_-"
    )
    axes[0].grid(True, which="both", ls="--", alpha=0.5)
    axes[0].legend()

    axes[1].axhline(0.0, color="black", lw=1.2, ls=":")
    axes[1].set_ylabel("Ω²(r, θ) (borné ±50)")
    axes[1].set_xlabel("Distance radiale à l'horizon interne (r - r_-)")
    axes[1].set_title(
        "Oscillations de signature et surfaces de rebroussement bohmien (Ω² = 0)"
    )
    axes[1].grid(True, which="both", ls="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close(fig)
    print(f"Figure sauvegardée -> {output_file}")


if __name__ == "__main__":
    plot_spin_comparison()
