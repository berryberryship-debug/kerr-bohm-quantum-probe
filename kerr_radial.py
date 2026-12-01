
"""
kerr_radial.py
--------------
Paramètres analytiques de Kerr, coordonnée tortue inter-horizons,
inversion numérique contrôlée, constante de séparation de Carter
et potentiel effectif de l'équation radiale.

Domaine :
    M > 0
    0 <= a < M
    r_- < r < r_+

Convention de coordonnée tortue :
    r* -> -infini lorsque r -> r_+
    r* -> +infini lorsque r -> r_-

La gravité de surface interne exposée par kappa_minus est sa
magnitude positive. La convention signée est également fournie.

IMPORTANT :
- L'inversion retourne un float r. À proximité extrême d'un horizon,
  ce float peut ne plus distinguer r de l'horizon correspondant.
- Les distances eps_minus et eps_plus restent accessibles avec
  r_from_r_star_detailed().
- La constante de Carter ci-dessous conserve le développement
  perturbatif d'ordre c² du script initial. Elle ne constitue pas
  un solveur exact de l'équation angulaire sphéroïdale.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, log1p, pi
from typing import Optional

import numpy as np
from scipy.optimize import brentq


_FLOAT_EPS = np.finfo(float).eps
_MIN_POSITIVE = np.finfo(float).tiny


def _finite_float(value: float, name: str) -> float:
    """Convertit une entrée en float et refuse NaN et infini."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} doit être un nombre réel.") from exc

    if not isfinite(result):
        raise ValueError(f"{name} doit être fini (reçu {value!r}).")

    return result


def _validate_integer(value: int, name: str, minimum: int = 0) -> int:
    """Valide un entier sans accepter silencieusement un float."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} doit être un entier.")

    result = int(value)

    if result < minimum:
        raise ValueError(f"{name} doit être >= {minimum}.")

    return result


@dataclass(frozen=True)
class KerrRadialInverse:
    """
    Résultat détaillé de l'inversion de r*.

    r :
        Coordonnée radiale représentable en float64.
    eps_minus :
        Distance mathématique r-r_- calculée dans la variable
        logarithmique.
    eps_plus :
        Distance mathématique r_+-r calculée dans la variable
        logarithmique.
    log_eps_minus / log_eps_plus :
        Représentations logarithmiques qui restent informatives
        même lorsque les distances sont sous la résolution float64.
    residual :
        Résidu r*_calculé-r*_demandé.
    branch :
        Branche asymptotique dominante.
    """
    r: float
    eps_minus: float
    eps_plus: float
    log_eps_minus: float
    log_eps_plus: float
    residual: float
    branch: str
    representable_interior: bool


@dataclass(frozen=True)
class KerrParameters:
    """Paramètres d'un trou noir de Kerr sous-critique (0 <= a < M)."""

    M: float = 1.0
    a: float = 0.9

    def __post_init__(self) -> None:
        M = _finite_float(self.M, "M")
        a = _finite_float(self.a, "a")

        if M <= 0.0:
            raise ValueError("La masse M doit être strictement positive.")

        if not (0.0 <= a < M):
            raise ValueError(
                f"Le spin doit vérifier 0 <= a < M "
                f"(reçu a={a}, M={M})."
            )

        object.__setattr__(self, "M", M)
        object.__setattr__(self, "a", a)

    @property
    def spin_ratio(self) -> float:
        """Rapport sans dimension a/M."""
        return self.a / self.M

    @property
    def discriminant(self) -> float:
        """Racine sqrt(M²-a²), évaluée sous forme factorisée."""
        return float(np.sqrt((self.M - self.a) * (self.M + self.a)))

    @property
    def r_plus(self) -> float:
        """Rayon de l'horizon externe."""
        return self.M + self.discriminant

    @property
    def r_minus(self) -> float:
        """Rayon de l'horizon interne de Cauchy."""
        # Forme rationalisée : limite les pertes de précision
        # lorsque a/M est faible.
        d = self.discriminant
        numerator = self.a * self.a
        denominator = self.M + d
        if numerator == 0.0:
            return 0.0
        return numerator / denominator

    @property
    def horizon_gap(self) -> float:
        """Écart radial r_+-r_-."""
        return 2.0 * self.discriminant

    @property
    def kappa_plus(self) -> float:
        """Magnitude positive de la gravité de surface externe."""
        gap = self.horizon_gap
        denominator = 2.0 * (self.r_plus**2 + self.a**2)
        return gap / denominator

    @property
    def kappa_minus(self) -> float:
        """Magnitude positive de la gravité de surface interne."""
        gap = self.horizon_gap
        denominator = 2.0 * (self.r_minus**2 + self.a**2)
        if denominator == 0.0:
            raise ZeroDivisionError(
                "La gravité de surface interne n'est pas définie "
                "dans cette représentation pour a=0."
            )
        return gap / denominator

    @property
    def kappa_minus_signed(self) -> float:
        """
        Convention signée usuelle pour l'horizon interne.

        La magnitude positive reste disponible dans kappa_minus.
        """
        return -self.kappa_minus

    @property
    def omega_H_plus(self) -> float:
        """Vitesse angulaire de l'horizon externe."""
        return self.a / (self.r_plus**2 + self.a**2)

    @property
    def omega_H_minus(self) -> float:
        """Vitesse angulaire de l'horizon interne."""
        if self.a == 0.0:
            return 0.0
        return self.a / (self.r_minus**2 + self.a**2)

    def delta(self, r: float) -> float:
        """Fonction métrique Delta(r)=(r-r_+)(r-r_-)."""
        r = _finite_float(r, "r")
        return (r - self.r_plus) * (r - self.r_minus)

    def _validate_inter_horizon_radius(self, r: float) -> float:
        r = _finite_float(r, "r")

        if not (self.r_minus < r < self.r_plus):
            raise ValueError(
                f"r={r:.17g} hors de l'intervalle inter-horizons "
                f"({self.r_minus:.17g}, {self.r_plus:.17g})."
            )

        return r

    def r_star_from_r(self, r: float) -> float:
        """
        Coordonnée tortue analytique dans la région inter-horizons.

        r* = r
             + [1/(2 kappa_+)] ln(r_+-r)
             - [1/(2 kappa_-)] ln(r-r_-)

        Les arguments logarithmiques ont ici les dimensions d'une
        longueur. Cette expression fixe implicitement une échelle
        de référence de longueur égale à l'unité utilisée pour M.
        Un changement de cette échelle ajoute une constante à r*.
        """
        r = self._validate_inter_horizon_radius(r)

        kp = self.kappa_plus
        km = self.kappa_minus

        if kp <= 0.0 or km <= 0.0:
            raise ArithmeticError("Gravité de surface non positive.")

        eps_plus = self.r_plus - r
        eps_minus = r - self.r_minus

        result = (
            r
            + np.log(eps_plus) / (2.0 * kp)
            - np.log(eps_minus) / (2.0 * km)
        )

        if not np.isfinite(result):
            raise FloatingPointError(
                "La coordonnée tortue a produit une valeur non finie."
            )

        return float(result)

    def r_from_r_star_detailed(
        self,
        r_star: float,
        *,
        xtol: float = 5e-14,
        rtol: float = 1e-13,
        max_bracket_steps: int = 256,
        residual_tolerance: Optional[float] = None,
    ) -> KerrRadialInverse:
        """
        Inversion robuste de r*(r).

        La variable interne est :
            z = ln[(r-r_-)/(r_+-r)]

        La fraction logistique correspondante est :
            x = 1/(1+exp(-z))

        Elle paramètre tout l'intervalle inter-horizons sans former
        directement une différence d'horizon dans l'équation à résoudre.

        La fonction r*(z) est monotone décroissante. Le zéro de r*
        n'est donc jamais utilisé pour sélectionner une branche.

        La sortie conserve les distances aux horizons dans leur
        représentation logarithmique, même si r s'arrondit à un horizon.
        """
        target = _finite_float(r_star, "r_star")
        xtol = _finite_float(xtol, "xtol")
        rtol = _finite_float(rtol, "rtol")

        if xtol <= 0.0 or rtol < 4.0 * _FLOAT_EPS:
            raise ValueError(
                "xtol doit être positif et rtol >= 4*epsilon_machine."
            )

        if max_bracket_steps < 1:
            raise ValueError("max_bracket_steps doit être >= 1.")

        span = self.horizon_gap

        if span <= 0.0:
            raise ArithmeticError("Intervalle inter-horizons dégénéré.")

        kp = self.kappa_plus
        km = self.kappa_minus
        inv_2kp = 1.0 / (2.0 * kp)
        inv_2km = 1.0 / (2.0 * km)

        log_span = log(span)

        def _logistic_logs(z: float) -> tuple[float, float]:
            """
            Retourne ln(eps_minus) et ln(eps_plus) sans calculer
            directement les petites distances.
            """
            if z >= 0.0:
                log_one_plus = z + log1p(exp(-z))
                log_x = -log_one_plus
                log_one_minus_x = -z - log_one_plus
            else:
                log_one_plus = log1p(exp(z))
                log_x = z - log_one_plus
                log_one_minus_x = -log_one_plus

            return (
                log_span + log_x,
                log_span + log_one_minus_x,
            )

        def _r_star_of_z(z: float) -> float:
            log_eps_minus, log_eps_plus = _logistic_logs(z)

            # Les exponentielles ne sont nécessaires que pour le terme r.
            # En extrême asymptotique, le terme dominant logarithmique
            # détermine déjà le signe et l'encadrement.
            if log_eps_minus < log(_MIN_POSITIVE):
                eps_minus_for_r = 0.0
            else:
                eps_minus_for_r = exp(log_eps_minus)

            r_value = self.r_minus + eps_minus_for_r

            return (
                r_value
                + inv_2kp * log_eps_plus
                - inv_2km * log_eps_minus
            )

        def f(z: float) -> float:
            return _r_star_of_z(z) - target

        # r*(z) décroît de +infini vers -infini.
        # Un encadrement symétrique est élargi jusqu'à encadrer la racine.
        z_low = -8.0
        z_high = 8.0

        f_low = f(z_low)
        f_high = f(z_high)

        steps = 0
        while f_low <= 0.0 and steps < max_bracket_steps:
            z_low *= 2.0
            f_low = f(z_low)
            steps += 1

        steps = 0
        while f_high >= 0.0 and steps < max_bracket_steps:
            z_high *= 2.0
            f_high = f(z_high)
            steps += 1

        if not (f_low > 0.0 and f_high < 0.0):
            raise RuntimeError(
                "Impossible d'encadrer la racine de r*(z). "
                f"f(z_low)={f_low}, f(z_high)={f_high}, "
                f"cible={target}."
            )

        z_solution = float(
            brentq(
                f,
                z_low,
                z_high,
                xtol=xtol,
                rtol=rtol,
                maxiter=1000,
                full_output=False,
                disp=True,
            )
        )

        log_eps_minus, log_eps_plus = _logistic_logs(z_solution)

        eps_minus = (
            exp(log_eps_minus)
            if log_eps_minus >= log(_MIN_POSITIVE)
            else 0.0
        )
        eps_plus = (
            exp(log_eps_plus)
            if log_eps_plus >= log(_MIN_POSITIVE)
            else 0.0
        )

        # Reconstitution radiale. Elle peut s'arrondir sur l'horizon
        # si la distance est inférieure à la résolution locale de float64.
        if eps_minus <= eps_plus:
            r_value = float(self.r_minus + eps_minus)
            branch = "inner_horizon_asymptotic"
        else:
            r_value = float(self.r_plus - eps_plus)
            branch = "outer_horizon_asymptotic"

        representable = (
            self.r_minus < r_value < self.r_plus
        )

        # Résidu calculé dans la variable z, sans réinjecter r arrondi.
        residual = float(_r_star_of_z(z_solution) - target)

        if residual_tolerance is None:
            residual_tolerance = 1e-9 * max(1.0, abs(target))
        else:
            residual_tolerance = _finite_float(
                residual_tolerance,
                "residual_tolerance",
            )
            if residual_tolerance <= 0.0:
                raise ValueError("residual_tolerance doit être positif.")

        if abs(residual) > residual_tolerance:
            raise RuntimeError(
                "Résidu excessif après inversion : "
                f"{residual:.6e} > {residual_tolerance:.6e}."
            )

        return KerrRadialInverse(
            r=r_value,
            eps_minus=float(eps_minus),
            eps_plus=float(eps_plus),
            log_eps_minus=float(log_eps_minus),
            log_eps_plus=float(log_eps_plus),
            residual=residual,
            branch=branch,
            representable_interior=representable,
        )

    def r_from_r_star(self, r_star: float) -> float:
        """
        Interface historique : retourne uniquement r.

        Pour les calculs asymptotiques, utiliser de préférence
        r_from_r_star_detailed() afin de ne pas perdre l'information
        sur les distances aux horizons.
        """
        return self.r_from_r_star_detailed(r_star).r


def carter_separation_constant(
    l: int,
    m: int,
    a: float,
    omega: float,
    mu: float = 0.0,
) -> float:
    """
    Constante de séparation angulaire de Carter lambda_lm.

    Approximation perturbative d'ordre c², avec :
        c² = a²(omega²-mu²)

    La formule conserve la convention du script initial :
        lambda = E_lm + a² omega² - 2 a m omega

    La validité quantitative de cette approximation doit être
    contrôlée lorsque |c²| devient grand.
    """
    l = _validate_integer(l, "l", minimum=0)

    if isinstance(m, bool) or not isinstance(m, (int, np.integer)):
        raise TypeError("m doit être un entier.")
    m = int(m)

    if abs(m) > l:
        raise ValueError(f"Le nombre azimutal m={m} doit vérifier |m| <= l={l}.")

    a = _finite_float(a, "a")
    omega = _finite_float(omega, "omega")
    mu = _finite_float(mu, "mu")

    if a < 0.0:
        raise ValueError("a doit être positif ou nul.")
    if mu < 0.0:
        raise ValueError("mu doit être positif ou nul.")

    c2 = a**2 * (omega**2 - mu**2)
    lam_0 = float(l * (l + 1))

    if l == 0:
        c_lm = 1.0 / 3.0
    else:
        numerator = 2.0 * (l**2 + l - 3.0 * m**2)
        denominator = (2.0 * l - 1.0) * (2.0 * l + 3.0)
        c_lm = (1.0 - numerator / denominator) / 2.0

    e_lm = lam_0 - c_lm * c2
    lambda_carter = e_lm + a**2 * omega**2 - 2.0 * a * m * omega

    if not isfinite(lambda_carter):
        raise FloatingPointError("Constante de Carter non finie.")

    return float(lambda_carter)


def effective_schrodinger_potential(
    r: float,
    params: KerrParameters,
    omega: float,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
) -> float:
    """
    Potentiel effectif W(r) dans :
        d²psi/dr*² + W(r) psi = 0

    Transformation radiale annoncée :
        psi(r) = sqrt(r²+a²) R_lm(r)

    ATTENTION :
    Cette expression est conservée depuis le modèle initial.
    Sa validation définitive exige de vérifier l'équation radiale
    exacte et la transformation utilisée dans integrate_modes.py.
    """
    if not isinstance(params, KerrParameters):
        raise TypeError("params doit être une instance de KerrParameters.")

    r = _finite_float(r, "r")
    omega = _finite_float(omega, "omega")
    mu = _finite_float(mu, "mu")

    if mu < 0.0:
        raise ValueError("mu doit être positif ou nul.")

    if r <= 0.0:
        raise ValueError("Le potentiel est évalué ici pour r > 0.")

    a = params.a
    M = params.M

    delta = params.delta(r)
    r2_a2 = r**2 + a**2

    if r2_a2 <= 0.0:
        raise ArithmeticError("r²+a² doit être strictement positif.")

    lam = carter_separation_constant(
        l=l,
        m=m,
        a=a,
        omega=omega,
        mu=mu,
    )

    H_r = r2_a2 * omega - a * m

    U_kin = (
        H_r**2 - delta * (mu**2 * r**2 + lam)
    ) / (r2_a2**2)

    V_geom = (
        delta / (r2_a2**4)
    ) * (
        (2.0 * M * r - 2.0 * a**2) * r2_a2
        + 3.0 * a**2 * delta
    )

    result = U_kin - V_geom

    if not np.isfinite(result):
        raise FloatingPointError(
            f"Potentiel non fini pour r={r}, omega={omega}."
        )

    return float(result)


def radial_diagnostics(
    params: KerrParameters,
    omega: float,
    l: int = 1,
    m: int = 1,
    mu: float = 0.0,
) -> dict:
    """
    Résumé analytique des échelles de Kerr et de la fréquence
    de corotation aux deux horizons.
    """
    omega = _finite_float(omega, "omega")
    mu = _finite_float(mu, "mu")

    k_plus = omega - m * params.omega_H_plus
    k_minus = omega - m * params.omega_H_minus

    return {
        "M": params.M,
        "a": params.a,
        "spin_ratio": params.spin_ratio,
        "r_plus": params.r_plus,
        "r_minus": params.r_minus,
        "horizon_gap": params.horizon_gap,
        "kappa_plus_magnitude": params.kappa_plus,
        "kappa_minus_magnitude": params.kappa_minus,
        "kappa_minus_signed": params.kappa_minus_signed,
        "omega_H_plus": params.omega_H_plus,
        "omega_H_minus": params.omega_H_minus,
        "k_plus": float(k_plus),
        "k_minus": float(k_minus),
        "lambda_carter_approx": carter_separation_constant(
            l, m, params.a, omega, mu
        ),
    }


if __name__ == "__main__":
    print("=== Diagnostics analytiques Kerr ===")

    for spin in (0.500, 0.900, 0.990, 0.999):
        params = KerrParameters(M=1.0, a=spin)
        diagnostics = radial_diagnostics(
            params,
            omega=0.8,
            l=1,
            m=1,
        )

        print(
            f"a/M={spin:.3f} | "
            f"r_-={params.r_minus:.8f} | "
            f"r_+={params.r_plus:.8f} | "
            f"kappa_-={params.kappa_minus:.8e} | "
            f"Omega_H^-={params.omega_H_minus:.8f} | "
            f"k_-={diagnostics['k_minus']:+.8e}"
        )

        for target in (-30.0, 0.0, 30.0):
            inverse = params.r_from_r_star_detailed(target)
            print(
                f"    r*={target:+.2f} -> r={inverse.r:.16g} | "
                f"branche={inverse.branch} | "
                f"résidu={inverse.residual:+.3e} | "
                f"représentable={inverse.representable_interior}"
            )
