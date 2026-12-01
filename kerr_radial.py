"""
kerr_radial.py
--------------
Paramètres analytiques de la métrique de Kerr, inversion de la coordonnée tortue r*(r)
et potentiel effectif de l'équation radiale de Carter-Schrödinger dans la région
inter-horizons (r_- < r < r_+).
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class KerrParameters:
    """Paramètres d'un trou noir de Kerr sous-critique (0 <= a < M)."""
    M: float = 1.0
    a: float = 0.9

    def __post_init__(self):
        if not (0.0 <= self.a < self.M):
            raise ValueError(
                f"Le paramètre de spin doit vérifier 0 <= a < M (reçu a={self.a}, M={self.M})."
            )

    @property
    def r_plus(self) -> float:
        """Rayon de l'horizon externe des événements r_+."""
        return self.M + np.sqrt(self.M**2 - self.a**2)

    @property
    def r_minus(self) -> float:
        """Rayon de l'horizon interne de Cauchy r_-."""
        return self.M - np.sqrt(self.M**2 - self.a**2)

    @property
    def kappa_plus(self) -> float:
        """Gravité de surface de l'horizon externe kappa_+ > 0."""
        return (self.r_plus - self.r_minus) / (2.0 * (self.r_plus**2 + self.a**2))

    @property
    def kappa_minus(self) -> float:
        """Gravité de surface de l'horizon interne kappa_- > 0."""
        return (self.r_plus - self.r_minus) / (2.0 * (self.r_minus**2 + self.a**2))

    @property
    def omega_H_plus(self) -> float:
        """Vitesse angulaire de l'horizon externe Omega_H^+."""
        return self.a / (self.r_plus**2 + self.a**2)

    @property
    def omega_H_minus(self) -> float:
        """Vitesse angulaire de l'horizon interne Omega_H^-."""
        return self.a / (self.r_minus**2 + self.a**2)

    def delta(self, r: float) -> float:
        """Fonction métrique Delta(r) = r^2 - 2Mr + a^2."""
        return (r - self.r_plus) * (r - self.r_minus)

    def r_star_from_r(self, r: float) -> float:
        """
        Coordonnée tortue analytique r*(r) dans l'intervalle r_- < r < r_+.
        Convention : r* -> -infini lorsque r -> r_+ et r* -> +infini lorsque r -> r_-.
        """
        if not (self.r_minus < r < self.r_plus):
            raise ValueError(
                f"r={r} hors de l'intervalle inter-horizons ({self.r_minus}, {self.r_plus})."
            )
        term_plus = (1.0 / (2.0 * self.kappa_plus)) * np.log(self.r_plus - r)
        term_minus = (1.0 / (2.0 * self.kappa_minus)) * np.log(r - self.r_minus)
        return r + term_plus - term_minus

    def r_from_r_star(self, r_star: float) -> float:
        """
        Inversion numérique exacte r(r*) dans (r_-, r_+) via recherche de racine bornée.
        """
        if r_star > 20.0:
            eps = np.exp(-2.0 * self.kappa_minus * (r_star - self.r_minus))
            r_low = self.r_minus + 0.1 * eps
            r_high = min(self.r_minus + 10.0 * eps, 0.5 * (self.r_minus + self.r_plus))
        elif r_star < -20.0:
            eps = np.exp(2.0 * self.kappa_plus * (r_star - self.r_plus))
            r_low = max(self.r_plus - 10.0 * eps, 0.5 * (self.r_minus + self.r_plus))
            r_high = self.r_plus - 0.1 * eps
        else:
            r_low = self.r_minus + 1e-14 * (self.r_plus - self.r_minus)
            r_high = self.r_plus - 1e-14 * (self.r_plus - self.r_minus)

        return brentq(
            lambda r: self.r_star_from_r(r) - r_star,
            r_low,
            r_high,
            xtol=1e-15,
            rtol=1e-15,
        )


def carter_separation_constant(
    l: int, m: int, a: float, omega: float, mu: float = 0.0
) -> float:
    """
    Constante de séparation angulaire de Carter lambda_{lm}(a*omega)
    par développement perturbatif d'ordre 2 en c^2 = a^2 * (omega^2 - mu^2).
    """
    if abs(m) > l:
        raise ValueError(f"Le nombre azimutal m={m} doit vérifier |m| <= l={l}.")

    c2 = (a**2) * (omega**2 - mu**2)
    lam_0 = float(l * (l + 1))

    if l == 0:
        c_lm = 1.0 / 3.0
    else:
        num = 2.0 * (l**2 + l - 3.0 * m**2)
        den = (2.0 * l - 1.0) * (2.0 * l + 3.0)
        c_lm = (1.0 - num / den) / 2.0

    e_lm = lam_0 - c_lm * c2
    lambda_carter = e_lm + (a**2) * (omega**2) - 2.0 * a * m * omega
    return lambda_carter


def effective_schrodinger_potential(
    r: float,
    params: KerrParameters,
    omega: float,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
) -> float:
    """
    Potentiel effectif total W(r) dans l'équation radiale sous forme de Schrödinger :
        d^2(psi)/d(r*)^2 + W(r) * psi = 0
    où psi(r) = sqrt(r^2 + a^2) * R_{lm}(r).
    """
    a = params.a
    M = params.M
    delta = params.delta(r)
    r2_a2 = r**2 + a**2

    lam = carter_separation_constant(l, m, a, omega, mu)

    H_r = r2_a2 * omega - a * m
    U_kin = (H_r**2 - delta * (mu**2 * r**2 + lam)) / (r2_a2**2)

    V_geom = (delta / (r2_a2**4)) * (
        (2.0 * M * r - 2.0 * a**2) * r2_a2 + 3.0 * (a**2) * delta
    )

    return U_kin - V_geom


if __name__ == "__main__":
    print("=== Vérification analytique des paramètres de Kerr (M=1.0, omega=0.8, m=1) ===")
    for spin in [0.500, 0.900, 0.990, 0.999]:
        p = KerrParameters(M=1.0, a=spin)
        k_minus = 0.8 - 1.0 * p.omega_H_minus
        print(
            f"a/M = {spin:5.3f} | r_- = {p.r_minus:.4f} | "
            f"kappa_- = {p.kappa_minus:.4f} | Omega_H^- = {p.omega_H_minus:.4f} | "
            f"k_- = {k_minus:+.4f}"
        )
