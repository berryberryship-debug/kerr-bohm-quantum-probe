"""
test_resonance.py
-----------------
Scan spectral fin autour de la fréquence critique de corotation de l'horizon interne
(omega = m * Omega_H^-, soit k_- = 0) pour vérifier l'extinction des oscillations
conformes de Bohm et l'ouverture de la fenêtre de transparence.
"""

import numpy as np
from kerr_radial import KerrParameters
from integrate_modes import integrate_carter_radial, compute_conformal_factor_profile


def scan_superradiant_window(
    spin: float = 0.9,
    l: int = 1,
    m: int = 1,
    n_freqs: int = 25,
    span: float = 0.05,
):
    params = KerrParameters(M=1.0, a=spin)
    omega_crit = m * params.omega_H_minus
    omegas = np.linspace(omega_crit - span, omega_crit + span, n_freqs)

    print(f"=== Scan de résonance autour de omega_crit = {omega_crit:.6f} (a/M = {spin}) ===")
    results = []
    for w in omegas:
        res = integrate_carter_radial(
            params=params,
            omega=float(w),
            l=l,
            m=m,
            r_star_min=-25.0,
            r_star_max=30.0,
            num_points=4000,
        )
        Q_m2, omega_sq = compute_conformal_factor_profile(res, theta=np.pi / 4.0)
        n_zeros = int(np.sum(np.diff(np.sign(omega_sq)) != 0))
        max_q = float(np.max(np.abs(Q_m2)))
        results.append((w, res.k_minus, res.reflection_ratio, n_zeros, max_q))
        print(
            f"omega = {w:.5f} | k_- = {res.k_minus:+.5f} | "
            f"|A_out/A_in| = {res.reflection_ratio:.4f} | "
            f"Zéros(Omega^2) = {n_zeros:2d} | max|Q/m^2| = {max_q:.3e}"
        )
    return results


if __name__ == "__main__":
    scan_superradiant_window(spin=0.900)
