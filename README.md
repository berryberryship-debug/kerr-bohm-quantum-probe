# Kerr Bohmian Quantum Probe (`kerr-bohm-quantum-probe`)

**Auteur :** Xioranne Lessard — Axiômes BaseLabs
**Domaine :** relativité générale, mécanique quantique bohmienne relativiste, métrique de Kerr, séparation de Carter
**Statut :** modèle analytique et solveur numérique inter-horizons ($r_- < r < r_+$)

---

## 1. Problématique scientifique

Ce dépôt étudie une extension, au cas de Kerr, d'une approche Madelung–Bohm appliquée à la propagation quantique en géométrie courbe.

Pour un trou noir de Kerr sous-extrémal ($0 \le a < M$), la région inter-horizons est paramétrée par

$$
r_- < r < r_+, \qquad r_\pm = M \pm \sqrt{M^2 - a^2},
$$

avec une coordonnée tortue choisie telle que

$$
r_* \to -\infty \quad (r \to r_+), \qquad r_* \to +\infty \quad (r \to r_-).
$$

Le dépôt construit un solveur radial fondé sur la séparation de Carter, une inversion logarithmique de $r_*(r)$ près des horizons et une évaluation analytique du facteur conforme bohmien.

> **Statut des résultats.** Les propriétés physiques annoncées ci-dessous sont des **hypothèses numériques à tester** par le protocole. Elles ne sont pas démontrées par la seule présence du code.

---

## 2. Hypothèses et observables testés

### 2.1 Comportement près de l'horizon interne

On teste, à partir du profil calculé,

$$
\frac{|Q|}{m^2} \propto \epsilon_-^{-1}, \qquad \epsilon_- = r - r_-,
$$

par une régression log-log de la forme

$$
\log\!\left(\frac{|Q|}{m^2}\right) = \alpha + p \,\log(\epsilon_-).
$$

La pente attendue, si cette loi est effectivement réalisée, est $p \simeq -1$.

La fonction `estimate_cauchy_divergence_slope()` effectue cette estimation sur une fenêtre asymptotique explicitement sélectionnée.

### 2.2 Facteur conforme et temps propre effectif

Le facteur étudié est

$$
\Omega^2(r,\theta) = 1 + \frac{Q(r,\theta)}{m^2}.
$$

Le solveur calcule aussi le temps propre effectif radial

$$
\widetilde{\tau} = \int \sqrt{\max(\Omega^2, 0)}\; dr_* .
$$

La fonction `compute_bohmian_proper_time()` fournit l'intégrale cumulée et sa valeur finale sur le domaine effectivement intégré.

> **Important.** Une augmentation numérique de cette intégrale ne prouve pas, à elle seule, une divergence logarithmique. Une loi asymptotique doit être ajustée et comparée sur plusieurs fenêtres de coupure.

### 2.3 Résonance interne

On examine également

$$
k_- = \omega - m\,\Omega_H^- .
$$

Le régime critique $k_- \simeq 0$ est traité séparément : la projection en ondes planes devient singulière, et le code bascule alors vers une base affine $\{1, r_*\}$.

> Cette bascule est un traitement numérique du problème de projection. Elle ne démontre pas, à elle seule, l'annulation d'une divergence physique.

---

## 3. Structure du dépôt

```
kerr-bohm-quantum-probe/
├── README.md
├── LICENSE
├── requirements.txt
├── kerr_radial.py               # Paramètres de Kerr, inversion r*(r), potentiel de Carter
├── integrate_modes.py           # Intégration DOP853, Wronskien, modes et facteur conforme
├── test_resonance.py            # Scan spectral autour de k_- = 0
├── plot_accessibility.py        # Profils Q(r,θ) et Ω²(r,θ)
├── compare_mass_effect.py       # Comparaison de l'effet d'une masse scalaire μ > 0
├── convergence.py               # Étude de convergence (ordre observé, Richardson)
├── extend_ring_singularity.py   # Balayage intérieur vers la singularité annulaire (solveur à raccorder)
├── measure_spin_effect.py       # Balayage en spin χ, comparaison à Schwarzschild (solveur à raccorder)
├── test_integration.py          # Tests d'intégration logicielle (solveurs factices)
└── sweep_slope_window.py        # Balayage de la pente log-log selon r*_max et tail_fraction
```

> **Source de la description ci-dessus.** Les rôles de `convergence.py`, `extend_ring_singularity.py` et `measure_spin_effect.py` sont déduits **uniquement** de `test_integration.py` (voir section 5). Le code source de ces trois modules n'a pas été relu ; leurs paramètres par défaut et leur usage en ligne de commande ne sont donc pas documentés ici.

---

## 4. Exécution rapide

Créer un environnement Python puis installer les dépendances.

**Linux / macOS :**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell :**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Les cinq scripts documentés peuvent ensuite être lancés avec :

```bash
python kerr_radial.py
python integrate_modes.py
python test_resonance.py
python plot_accessibility.py
python compare_mass_effect.py
```

Les tests d'intégration logicielle se lancent avec :

```bash
python test_integration.py
# ou
python -m unittest -v test_integration
```

> `extend_ring_singularity.py` et `measure_spin_effect.py` ne sont **pas** dans la liste d'exécution rapide : sans solveur fourni, leur fonction `main()` lève volontairement `NotImplementedError` (voir section 5.4).

### Valeurs numériques de référence

Les valeurs de référence sont **celles effectivement produites** par les versions exécutées des scripts. Elles ne sont pas codées arbitrairement dans ce README.

Après exécution, conserver les sorties `stdout` et les figures avec les paramètres utilisés. Pour une comparaison reproductible, noter au minimum :

- $M$, $a$, $\omega$, $l$, $m$, $\mu$ ;
- `k_plus` et `k_minus` ;
- `wronskian_drift` ;
- `reflection_ratio`, lorsque la base plane est applicable ;
- la pente log-log estimée par `estimate_cauchy_divergence_slope()` ;
- la valeur finale et, si disponible, les valeurs cumulées de `compute_bohmian_proper_time()`.

Aucune valeur numérique non produite par le code ne doit être présentée comme un résultat de référence.

---

## 5. Modules d'orchestration et tests d'intégration

Cette section décrit ce que `test_integration.py` vérifie effectivement.

> **Limite conservée.** Les deux raccordements physiques restent volontairement en `NotImplementedError`. Les tests vérifient l'**intégration logicielle**, et non le comportement du modèle Kerr–Madelung–Bohm. Les solveurs réels sont remplacés dans les tests par des **solveurs factices à convergence d'ordre 1 connue**.

### 5.1 `convergence.py`

`convergence_study(valeurs, refinement_ratio=..., tolerance=...)` utilise les **trois dernières** valeurs de la liste et ne modifie pas l'entrée. Elle retourne notamment :

- `observed_order`
- `richardson_extrapolated_value`
- `fine_grid_error_estimate`
- `convergence_status`

Statuts testés : `converging_but_tolerance_not_reached`, `converged_within_requested_tolerance`, `relative_error_not_defined`, `oscillatory_non_monotonic`, `not_convergent_or_non_asymptotic`, `saturated_or_stable`, `saturated_or_not_assessable`, `not_assessable_non_finite_value`.

Une `ValueError` est levée pour moins de trois valeurs, un `refinement_ratio` ≤ 1, non fini ou booléen, et une `tolerance` ≤ 0.

### 5.2 `extend_ring_singularity.py`

- `InteriorDomainConfig` et `validate_config` : configuration et validation (masse, résolution de base, facteur de convergence, coupure près de la singularité, liste de $\chi$ et de $\theta \in [0,\pi]$).
- `compute_kerr_interior_invariants` : retourne `sigma`, `delta`, `kretschmann`. Tests : $\Sigma = 0$ à l'équateur pour $r = 0$ rend `kretschmann` infini ; pour $M=1$, $a=0.5$, $r=1$, `delta` vaut $-0.75$.
- `evaluate_interior_point` : appelle le solveur à trois résolutions (`[100, 200, 400]` pour une base de 100), classe le `regime` (`kerr_ring_singularity_approach`, `schwarzschild_central_singularity_approach`, `kerr_off_equatorial_disk_approach`) et compare la régularité de Cauchy entre résolutions. Si l'intervalle radial est invalide, le solveur n'est pas lancé (`not_run_invalid_radial_interval`).
- `export_interior_report` : écrit `ring_singularity_extension.csv` et `ring_singularity_report.json` (les valeurs infinies sont exportées en `null` dans le JSON).
- `run_interior_quantum_extension` : **raccordement physique non implémenté** (`NotImplementedError`).

### 5.3 `measure_spin_effect.py`

- `SweepConfig` et `validate_config` : configuration du balayage en spin $\chi$.
- `compute_kerr_kinematics` : retourne `r_plus`, `r_minus`, `omega_plus`, `kappa_plus`, `omega_minus`, `kappa_minus`, `kappa_minus_abs`, `omega_rel_plus`. Pour $\chi = 0$, les grandeurs de l'horizon interne valent `None`.
- `evaluate_single_spin` : même schéma à trois résolutions ; contrôle la stabilité du nombre de changements de signe de $Q$ ; pour $\chi = 0$, la convergence de $\tau$ est marquée `not_applicable_no_schwarzschild_inner_horizon`.
- `attach_schwarzschild_deltas` : ajoute les écarts à la référence Schwarzschild ($\chi = 0$) ; lève une `ValueError` sans référence. Statuts : `reference`, `partial_common_geometry_only`.
- `export_results` : écrit `spin_effect_comparison.csv` et `spin_effect_report.json`.
- `run_existing_quantum_pipeline` : **raccordement physique non implémenté** (`NotImplementedError`).

### 5.4 Ce que les tests garantissent, et ne garantissent pas

| Vérifié | Non vérifié |
|---|---|
| Intégration entre modules, exports CSV/JSON, validations | Comportement physique du modèle Kerr–Madelung–Bohm |
| Détection d'instabilités (Cauchy, changements de signe) sur solveurs factices | Convergence des vrais solveurs |
| `NotImplementedError` maintenu sur les deux raccordements, et sur les deux `main()` appelés sans solveur | Toute valeur physique de référence |

---

## 5bis. Résultats numériques reproductibles (diagnostic de pente)

Sorties produites par `sweep_slope_window.py`, qui appelle `integrate_carter_radial`, `compute_conformal_factor_profile` et `estimate_cauchy_divergence_slope` sans les modifier.

**Paramètres :** $M=1$, $\omega=0.8$, $l=m=1$, $\mu=0$, $r_{*,min}=-35$, `num_points` $=40\,(r_{*,max}+35)$, $\theta=\pi/4$, `include_angular_term=False`, `hbar_over_m=1`, `tail_fraction=0.2`.
**Environnement :** Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1.

| $a/M$ | $k_-$ | $r_{*,max}$ | $\epsilon_-$ terminal | pente $p$ | $R^2$ | `wronskian_drift` |
|---|---|---|---|---|---|---|
| 0.5 | −1.066025 | 10 | 4.2e-25 | −1.0036 | 0.9969 | 1.2e-11 |
| 0.5 | −1.066025 | 20 | 3.6e-53 | −0.9998 | 0.9978 | 1.2e-11 |
| 0.5 | −1.066025 | 35 | 2.8e-95 | −0.9999 | 0.9987 | 1.2e-11 |
| 0.9 | +2.283392e-03 | 35 | 2.0e-12 | −0.7689 | 1.0000 | 3.9e-12 |
| 0.9 | +2.283392e-03 | 100 | 3.0e-34 | −1.0044 | 1.0000 | 3.9e-12 |
| 0.9 | +2.283392e-03 | 200 | 8.3e-68 | −1.0001 | 1.0000 | 3.9e-12 |
| 0.99 | +0.2237034 | 35 | 6.8e-04 | −0.5948 | 0.1529 | 3.8e-12 |
| 0.99 | +0.2237034 | 100 | 1.6e-08 | −1.1064 | 0.7023 | 3.8e-12 |
| 0.99 | +0.2237034 | 200 | 1.2e-15 | −0.9955 | 0.8663 | 4.0e-12 |
| 0.99 | +0.2237034 | 400 | 6.3e-30 | −0.9958 | 0.9545 | 4.4e-12 |

**Lecture, sans extrapolation :**
- La pente se rapproche de $-1$ lorsque la fenêtre est assez étendue pour que $\epsilon_-$ devienne très petit.
- Avec une fenêtre courte, la pente s'écarte de $-1$ ($a=0.9$, $r_{*,max}=35$ : $-0.77$).
- Pour $a=0.99$, $R^2$ reste modeste (0.87–0.95) et la pente dépend de la fraction de queue (avec `tail_fraction=0.05` : $-0.90$ à $r_{*,max}=200$ et $-0.91$ à $400$).
- Ces résultats sont des diagnostics numériques (voir section 7), et non une démonstration de la loi $\epsilon_-^{-1}$.

---

## 6. Contrats numériques

### Inversion de $r_*$

L'inversion près des horizons est réalisée en variables logarithmiques :

- branche interne : $u = \ln(r - r_-)$ ;
- branche externe : $v = \ln(r_+ - r)$.

Les quantités `eps_minus` et `eps_plus` sont conservées explicitement, afin que les calculs sensibles à la proximité des horizons ne dépendent pas de la représentation directe de $r$ en `float64`.

### Intégration

L'équation radiale est intégrée avec `scipy.integrate.solve_ivp` et la méthode `DOP853`.

Le Wronskien numérique est suivi comme diagnostic de conservation :

$$
W_{\mathrm{flux}} = \operatorname{Im}\!\left(\psi^{*}\,\partial_{r_*}\psi\right).
$$

### Régime $k_- \simeq 0$

Pour `abs(k_minus) < 1e-6`, la projection en ondes planes est remplacée par une représentation affine locale.

---

## 7. Limites

- Le dépôt traite le cas sous-extrémal $0 \le a < M$. Le cas exactement extrémal $a = M$ n'est pas intégré par `KerrParameters`.
- La constante de séparation de Carter utilisée est une approximation perturbative en $c^2 = a^2(\omega^2 - \mu^2)$. Elle ne doit pas être présentée comme la valeur exacte générale des valeurs propres sphéroïdales.
- Le facteur conforme est évalué sur une construction radiale et, sauf activation explicite de `include_angular_term`, ne contient pas la contribution angulaire complète.
- Une divergence observée sur une fenêtre numérique finie doit être distinguée d'une divergence asymptotique mathématique.
- La résonance $k_- = 0$ nécessite une analyse spécifique ; la bascule de base numérique ne prouve pas, à elle seule, une « transparence » physique.
- Les affirmations physiques doivent être séparées des diagnostics numériques et des hypothèses de modèle.

---

## 8. Licence

Voir [`LICENSE`](LICENSE).
