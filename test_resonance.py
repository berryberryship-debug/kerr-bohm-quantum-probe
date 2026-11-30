"""
test_resonance.py
-----------------
Scan spectral fin autour de la fréquence critique de corotation de l'horizon interne
(ω = m · Ω_H⁻, soit k₋ = 0) pour vérifier :
  - l'extinction des oscillations conformes de Bohm,
  - l'ouverture de la fenêtre de transparence (superradiance).

Cette version gère explicitement le régime singulier k₋ → 0 :
  - détection des points où la projection asymptotique devient numériquement instable,
  - marquage des points « suspects » (ratio artificiellement proche de 1),
  - résumé diagnostique clair.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import List, Sequence

import numpy as np

from kerr_radial import KerrParameters
from integrate_modes import integrate_carter_radial, compute_conformal_factor_profile


# ---------------------------------------------------------------------------
# Seuils de diagnostic pour le régime k₋ → 0
# ---------------------------------------------------------------------------
K_MINUS_SINGULAR = 1e-6      # en dessous, la projection sur e^{±i k₋ r*} est douteuse
RATIO_NEAR_ONE   = 1e-3      # |ratio - 1| < ce seuil + |k₋| petit → projection suspecte


@dataclass(frozen=True)
class ResonancePoint:
    """Résultat pour une fréquence unique."""
    omega: float
    k_minus: float
    reflection_ratio: float
    n_zeros_omega_sq: int
    max_abs_Q_over_m2: float
    near_critical: bool = False       # |k₋| < K_MINUS_SINGULAR
    projection_suspect: bool = False  # ratio ≈ 1 à cause de la singularité de projection


def _adaptive_omegas(
    omega_crit: float,
    span: float,
    n_freqs: int,
    densify_factor: float = 2.5,
) -> np.ndarray:
    """Échantillonnage densifié autour de ω_crit via une transformation tanh."""
    if n_freqs < 3:
        return np.linspace(omega_crit - span, omega_crit + span, n_freqs)

    t = np.linspace(-1.0, 1.0, n_freqs)
    u = np.tanh(densify_factor * t) / np.tanh(densify_factor)
    return omega_crit + span * u


def _count_zeros(arr: np.ndarray, atol: float = 1e-12) -> int:
    """Compte les changements de signe en ignorant les valeurs quasi-nulles."""
    clean = np.where(np.abs(arr) < atol, 0.0, arr)
    signs = np.sign(clean)
    nonzero = signs[signs != 0]
    if len(nonzero) < 2:
        return 0
    return int(np.sum(np.diff(nonzero) != 0))


def scan_superradiant_window(
    spin: float = 0.9,
    l: int = 1,
    m: int = 1,
    n_freqs: int = 41,
    span: float = 0.05,
    r_star_min: float = -25.0,
    r_star_max: float = 30.0,
    num_points: int = 4000,
    theta: float = np.pi / 4.0,
    adaptive: bool = True,
    densify_factor: float = 2.5,
    verbose: bool = True,
) -> List[ResonancePoint]:
    """
    Scanne la fenêtre autour de ω_crit = m · Ω_H⁻.

    Returns
    -------
    Liste de ResonancePoint triée par omega croissant.
    """
    params = KerrParameters(M=1.0, a=spin)
    omega_crit = m * params.omega_H_minus

    if adaptive:
        omegas = _adaptive_omegas(omega_crit, span, n_freqs, densify_factor)
    else:
        omegas = np.linspace(omega_crit - span, omega_crit + span, n_freqs)

    if verbose:
        print(
            f"=== Scan de résonance autour de ω_crit = {omega_crit:.8f} "
            f"(a/M = {spin:.4f}, ℓ = {l}, m = {m}) ==="
        )
        print(
            f"    fenêtre : [{omega_crit - span:.6f}, {omega_crit + span:.6f}] "
            f"({n_freqs} points, adaptatif={adaptive})"
        )
        print(
            f"    seuils  : |k₋| < {K_MINUS_SINGULAR:.0e} → near_critical ; "
            f"|ratio-1| < {RATIO_NEAR_ONE:.0e} + near_critical → projection_suspect"
        )
        print("-" * 110)

    results: List[ResonancePoint] = []

    for i, w in enumerate(omegas):
        res = integrate_carter_radial(
            params=params,
            omega=float(w),
            l=l,
            m=m,
            r_star_min=r_star_min,
            r_star_max=r_star_max,
            num_points=num_points,
        )

        Q_m2, omega_sq = compute_conformal_factor_profile(res, theta=theta)
        n_zeros = _count_zeros(omega_sq)
        max_q = float(np.max(np.abs(Q_m2)))

        k_abs = abs(res.k_minus)
        near_crit = k_abs < K_MINUS_SINGULAR
        ratio_suspect = near_crit and abs(res.reflection_ratio - 1.0) < RATIO_NEAR_ONE

        point = ResonancePoint(
            omega=float(w),
            k_minus=float(res.k_minus),
            reflection_ratio=float(res.reflection_ratio),
            n_zeros_omega_sq=n_zeros,
            max_abs_Q_over_m2=max_q,
            near_critical=near_crit,
            projection_suspect=ratio_suspect,
        )
        results.append(point)

        if verbose:
            flags = []
            if near_crit:
                flags.append("NEAR")
            if ratio_suspect:
                flags.append("SUSPECT")
            flag_str = f"  [{' '.join(flags)}]" if flags else ""

            print(
                f"[{i+1:3d}/{n_freqs}]  ω = {w:+.7f}  |  "
                f"k₋ = {res.k_minus:+.6e}  |  "
                f"|A_out/A_in| = {res.reflection_ratio:8.5f}  |  "
                f"zéros(Ω²) = {n_zeros:2d}  |  "
                f"max|Q/m²| = {max_q:.3e}"
                f"{flag_str}"
            )

    if verbose:
        _print_summary(results, omega_crit)

    return results


def _print_summary(results: Sequence[ResonancePoint], omega_crit: float) -> None:
    """Résumé diagnostique, avec attention particulière au régime k₋ → 0."""
    print("-" * 110)

    # Point le plus proche de k₋ = 0
    idx_crit = int(np.argmin([abs(p.k_minus) for p in results]))
    p_crit = results[idx_crit]

    ratios = np.array([p.reflection_ratio for p in results])
    zeros = np.array([p.n_zeros_omega_sq for p in results])
    n_near = sum(1 for p in results if p.near_critical)
    n_suspect = sum(1 for p in results if p.projection_suspect)

    print("Point le plus proche de k₋ = 0 :")
    print(f"    ω          = {p_crit.omega:.10f}  (Δω = {p_crit.omega - omega_crit:+.3e})")
    print(f"    k₋         = {p_crit.k_minus:+.6e}")
    print(f"    |A_out/A_in| = {p_crit.reflection_ratio:.6f}")
    print(f"    zéros(Ω²)  = {p_crit.n_zeros_omega_sq}")
    print(f"    max|Q/m²|  = {p_crit.max_abs_Q_over_m2:.3e}")
    print(f"    near_critical      = {p_crit.near_critical}")
    print(f"    projection_suspect = {p_crit.projection_suspect}")

    if p_crit.projection_suspect:
        print()
        print("  ⚠  ATTENTION : ce point est marqué projection_suspect.")
        print("     Le rapport |A_out/A_in| ≈ 1 est très probablement un artefact")
        print("     de la projection asymptotique (division par un k₋ trop petit).")
        print("     La disparition des zéros de Ω² reste, elle, une signature physique")
        print("     de l'extinction de la barrière oscillante de Bohm.")

    print()
    print("Statistiques sur la fenêtre :")
    print(f"    |A_out/A_in|     min = {ratios.min():.5f}   /  max = {ratios.max():.5f}")
    print(f"    zéros(Ω²)        min = {zeros.min()}         /  max = {zeros.max()}")
    print(f"    points near_critical      : {n_near}")
    print(f"    points projection_suspect : {n_suspect}")

    # Largeur approximative de la zone où les zéros ont disparu
    zero_mask = zeros == 0
    if np.any(zero_mask):
        omega_zeros = np.array([p.omega for p in results])[zero_mask]
        width = omega_zeros.max() - omega_zeros.min()
        print(f"    largeur de la zone n_zeros=0 : Δω ≈ {width:.6f}")
    else:
        print("    aucune zone avec n_zeros = 0 détectée dans la fenêtre.")

    print()


def save_results_csv(results: Sequence[ResonancePoint], path: str | Path) -> None:
    """Écrit les résultats dans un fichier CSV (tous les champs du dataclass)."""
    path = Path(path)
    if not results:
        print("Aucun résultat à sauvegarder.")
        return

    fieldnames = [f.name for f in fields(ResonancePoint)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in results:
            writer.writerow(asdict(p))
    print(f"Résultats sauvegardés → {path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan de la fenêtre de transparence / extinction des oscillations de Bohm "
            "autour de ω = m · Ω_H⁻ (gestion explicite du régime k₋ → 0)."
        )
    )
    parser.add_argument("--spin", type=float, default=0.9, help="Paramètre de spin a/M")
    parser.add_argument("--l", type=int, default=1, help="Nombre quantique multipolaire ℓ")
    parser.add_argument("--m", type=int, default=1, help="Nombre quantique azimutal m")
    parser.add_argument("--n-freqs", type=int, default=41, help="Nombre de fréquences")
    parser.add_argument("--span", type=float, default=0.05, help="Demi-largeur de la fenêtre (Δω)")
    parser.add_argument("--r-star-min", type=float, default=-25.0)
    parser.add_argument("--r-star-max", type=float, default=30.0)
    parser.add_argument("--num-points", type=int, default=4000)
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Désactiver l'échantillonnage adaptatif (maillage linéaire)",
    )
    parser.add_argument(
        "--densify",
        type=float,
        default=2.5,
        help="Facteur de densification de l'échantillonnage adaptatif (défaut 2.5)",
    )
    parser.add_argument("--csv", type=str, default=None, help="Chemin du fichier CSV de sortie")
    parser.add_argument("--quiet", action="store_true", help="Mode silencieux")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    results = scan_superradiant_window(
        spin=args.spin,
        l=args.l,
        m=args.m,
        n_freqs=args.n_freqs,
        span=args.span,
        r_star_min=args.r_star_min,
        r_star_max=args.r_star_max,
        num_points=args.num_points,
        adaptive=not args.no_adaptive,
        densify_factor=args.densify,
        verbose=not args.quiet,
    )

    if args.csv:
        save_results_csv(results, args.csv)
