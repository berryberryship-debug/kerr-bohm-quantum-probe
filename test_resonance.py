"""
test_resonance.py
-----------------
Scan spectral fin autour de la fréquence critique de corotation de l'horizon interne
(ω = m · Ω_H⁻, soit k₋ = 0).

Diagnostics :
  - extinction éventuelle des oscillations du facteur conforme Ω²,
  - évolution de la rétrodiffusion interne,
  - comportement numérique de la projection asymptotique lorsque k₋ → 0,
  - largeur de la zone où aucun changement de signe de Ω² n'est détecté.

IMPORTANT :
La proximité de k₋ = 0 rend la décomposition en ondes planes
exp(± i k₋ r*) mal conditionnée. Les rapports A_out/A_in dans cette
zone sont donc marqués comme potentiellement non fiables.

Le script ne transforme pas à lui seul l'absence de zéros de Ω² en
preuve d'une « fenêtre de transparence » physique : il fournit un
diagnostic numérique à confronter à l'analyse asymptotique.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Sequence

import numpy as np

from kerr_radial import KerrParameters
from integrate_modes import (
    K_MINUS_AFFINE_THRESHOLD,
    compute_conformal_factor_profile,
    integrate_carter_radial,
)


# ---------------------------------------------------------------------------
# Seuils de diagnostic
# ---------------------------------------------------------------------------

K_MINUS_SINGULAR = 1e-6
RATIO_NEAR_ONE = 1e-3


@dataclass(frozen=True)
class ResonancePoint:
    """Résultat numérique pour une fréquence unique."""

    omega: float
    k_minus: float
    reflection_ratio: float
    n_zeros_omega_sq: int
    max_abs_Q_over_m2: float
    near_critical: bool = False
    projection_suspect: bool = False


def _adaptive_omegas(
    omega_crit: float,
    span: float,
    n_freqs: int,
    densify_factor: float = 2.5,
) -> np.ndarray:
    """
    Génère un maillage spectral densifié autour de ω_crit.

    La transformation tanh concentre les points près de la fréquence
    critique tout en conservant les bornes ±span.
    """
    if n_freqs < 3:
        return np.linspace(
            omega_crit - span,
            omega_crit + span,
            n_freqs,
        )

    t = np.linspace(-1.0, 1.0, n_freqs)

    if densify_factor <= 0.0:
        raise ValueError("densify_factor doit être strictement positif.")

    denom = np.tanh(densify_factor)
    u = np.tanh(densify_factor * t) / denom

    return omega_crit + span * u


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
    Scanne la fenêtre autour de

        ω_crit = m Ω_H^-.

    Returns
    -------
    Liste de ResonancePoint triée par fréquence croissante.
    """
    if not (0.0 <= spin < 1.0):
        raise ValueError("spin doit satisfaire 0 <= spin < 1.")

    if n_freqs < 1:
        raise ValueError("n_freqs doit être >= 1.")

    if span <= 0.0:
        raise ValueError("span doit être strictement positif.")

    params = KerrParameters(M=1.0, a=spin)
    omega_crit = m * params.omega_H_minus

    if adaptive:
        omegas = _adaptive_omegas(
            omega_crit,
            span,
            n_freqs,
            densify_factor,
        )
    else:
        omegas = np.linspace(
            omega_crit - span,
            omega_crit + span,
            n_freqs,
        )

    if verbose:
        print(
            f"=== Scan de résonance autour de ω_crit = {omega_crit:.8f} "
            f"(a/M = {spin:.4f}, ℓ = {l}, m = {m}) ==="
        )
        print(
            f"    fenêtre : "
            f"[{omega_crit - span:.6f}, {omega_crit + span:.6f}] "
            f"({n_freqs} points, adaptatif={adaptive})"
        )
        print(
            f"    seuil affine : |k₋| < "
            f"{K_MINUS_AFFINE_THRESHOLD:.0e}"
        )
        print("-" * 110)

    results: List[ResonancePoint] = []

    for i, omega_value in enumerate(omegas):
        res = integrate_carter_radial(
            params=params,
            omega=float(omega_value),
            l=l,
            m=m,
            r_star_min=r_star_min,
            r_star_max=r_star_max,
            num_points=num_points,
        )

        Q_m2, omega_sq = compute_conformal_factor_profile(
            res,
            theta=theta,
        )

        n_zeros = _count_zeros(omega_sq)
        max_q = float(np.max(np.abs(Q_m2)))

        k_abs = abs(float(res.k_minus))
        near_critical = k_abs < K_MINUS_SINGULAR

        ratio_finite = np.isfinite(res.reflection_ratio)

        projection_suspect = (
            near_critical
            and ratio_finite
            and abs(res.reflection_ratio - 1.0) < RATIO_NEAR_ONE
        )

        point = ResonancePoint(
            omega=float(omega_value),
            k_minus=float(res.k_minus),
            reflection_ratio=float(res.reflection_ratio),
            n_zeros_omega_sq=n_zeros,
            max_abs_Q_over_m2=max_q,
            near_critical=near_critical,
            projection_suspect=projection_suspect,
        )

        results.append(point)

        if verbose:
            flags: list[str] = []

            if near_critical:
                flags.append("NEAR")

            if projection_suspect:
                flags.append("SUSPECT")

            if res.asymptotic_basis == "affine":
                flags.append("AFFINE")

            flag_str = f"  [{' '.join(flags)}]" if flags else ""

            ratio_text = (
                f"{res.reflection_ratio:8.5f}"
                if np.isfinite(res.reflection_ratio)
                else "     N/A"
            )

            print(
                f"[{i + 1:3d}/{n_freqs}]  "
                f"ω = {omega_value:+.9f}  |  "
                f"k₋ = {res.k_minus:+.6e}  |  "
                f"|A_out/A_in| = {ratio_text}  |  "
                f"zéros(Ω²) = {n_zeros:2d}  |  "
                f"max|Q/m²| = {max_q:.3e}"
                f"{flag_str}"
            )

    if verbose:
        _print_summary(results, omega_crit)

    return results


def _print_summary(
    results: Sequence[ResonancePoint],
    omega_crit: float,
) -> None:
    """Affiche un résumé diagnostique du scan."""

    if not results:
        print("Aucun résultat.")
        return

    print("-" * 110)

    idx_crit = int(
        np.argmin([abs(p.k_minus) for p in results])
    )
    p_crit = results[idx_crit]

    finite_ratios = np.array(
        [
            p.reflection_ratio
            for p in results
            if np.isfinite(p.reflection_ratio)
        ],
        dtype=float,
    )

    zeros = np.array(
        [p.n_zeros_omega_sq for p in results],
        dtype=int,
    )

    n_near = sum(
        1 for p in results if p.near_critical
    )

    n_suspect = sum(
        1 for p in results if p.projection_suspect
    )

    print("Point le plus proche de k₋ = 0 :")
    print(
        f"    ω              = {p_crit.omega:.10f} "
        f"(Δω = {p_crit.omega - omega_crit:+.3e})"
    )
    print(f"    k₋             = {p_crit.k_minus:+.6e}")

    if np.isfinite(p_crit.reflection_ratio):
        print(
            f"    |A_out/A_in|   = "
            f"{p_crit.reflection_ratio:.6f}"
        )
    else:
        print("    |A_out/A_in|   = N/A (base affine)")

    print(f"    zéros(Ω²)      = {p_crit.n_zeros_omega_sq}")
    print(
        f"    max|Q/m²|      = "
        f"{p_crit.max_abs_Q_over_m2:.3e}"
    )
    print(
        f"    near_critical  = "
        f"{p_crit.near_critical}"
    )
    print(
        f"    projection_suspect = "
        f"{p_crit.projection_suspect}"
    )

    if p_crit.projection_suspect:
        print()
        print("  ⚠  Projection asymptotique suspecte.")
        print(
            "     Le rapport |A_out/A_in| est conditionné par "
            "1/k₋ lorsque la base plane est utilisée."
        )
        print(
            "     Il ne doit donc pas être interprété seul "
            "au voisinage de k₋ = 0."
        )

    print()
    print("Statistiques sur la fenêtre :")

    if finite_ratios.size:
        print(
            f"    |A_out/A_in|  min = "
            f"{finite_ratios.min():.5f} / "
            f"max = {finite_ratios.max():.5f}"
        )
    else:
        print("    |A_out/A_in|  aucun rapport fini")

    print(
        f"    zéros(Ω²)     min = {zeros.min()} / "
        f"max = {zeros.max()}"
    )
    print(
        f"    points near_critical      : {n_near}"
    )
    print(
        f"    points projection_suspect : {n_suspect}"
    )

    zero_mask = zeros == 0

    if np.any(zero_mask):
        omega_zero = np.array(
            [p.omega for p in results],
            dtype=float,
        )[zero_mask]

        width = omega_zero.max() - omega_zero.min()

        print(
            f"    largeur brute de la zone "
            f"n_zeros=0 : Δω ≈ {width:.6f}"
        )
    else:
        print(
            "    aucune zone avec n_zeros = 0 "
            "détectée dans la fenêtre."
        )

    print()
    print(
        "Interprétation : ce scan constitue un diagnostic numérique "
        "de la transition autour de k₋ = 0. Une interprétation "
        "physique de la transparence nécessite l'analyse asymptotique "
        "correspondante."
    )
    print()


def save_results_csv(
    results: Sequence[ResonancePoint],
    path: str | Path,
) -> None:
    """Écrit tous les résultats dans un fichier CSV."""

    path = Path(path)

    if not results:
        print("Aucun résultat à sauvegarder.")
        return

    fieldnames = [
        f.name for f in fields(ResonancePoint)
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for point in results:
            writer.writerow(asdict(point))

    print(
        f"Résultats sauvegardés → {path.resolve()}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan spectral autour de ω = m · Ω_H⁻ "
            "et diagnostic du régime k₋ → 0."
        )
    )

    parser.add_argument(
        "--spin",
        type=float,
        default=0.9,
        help="Paramètre de spin a/M",
    )
    parser.add_argument(
        "--l",
        type=int,
        default=1,
        help="Nombre quantique multipolaire ℓ",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=1,
        help="Nombre quantique azimutal m",
    )
    parser.add_argument(
        "--n-freqs",
        type=int,
        default=41,
        help="Nombre de fréquences",
    )
    parser.add_argument(
        "--span",
        type=float,
        default=0.05,
        help="Demi-largeur de la fenêtre spectrale",
    )
    parser.add_argument(
        "--r-star-min",
        type=float,
        default=-25.0,
    )
    parser.add_argument(
        "--r-star-max",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=4000,
    )
    parser.add_argument(
        "--theta",
        type=float,
        default=np.pi / 4.0,
        help="Angle polaire en radians",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Désactiver le maillage spectral adaptatif",
    )
    parser.add_argument(
        "--densify",
        type=float,
        default=2.5,
        help="Facteur de densification autour de ω_crit",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Chemin du CSV de sortie",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Mode silencieux",
    )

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
        theta=args.theta,
        adaptive=not args.no_adaptive,
        densify_factor=args.densify,
        verbose=not args.quiet,
    )

    if args.csv:
        save_results_csv(
            results,
            args.csv,
        )
