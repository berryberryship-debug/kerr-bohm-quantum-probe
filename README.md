# Kerr Bohmian Quantum Probe (`kerr-bohm-quantum-probe`)

**Auteur :** Xioranne Lessard — Axiômes BaseLabs  
**Domaine :** Relativité générale, mécanique quantique bohmienne relativiste, métrique de Kerr, séparation de Carter  
**Statut :** Modèle analytique et solveur numérique inter-horizons ($r_- < r < r_+$)

---

## 1. Problématique scientifique

Les travaux récents sur les sondes quantiques en géométrie courbe (Cheriyodathillathu et al., *Physics Letters B*, 2026) ont montré que le couplage quantique de Madelung-Bohm rend la singularité centrale ($r = 0$) d'un trou noir statique de Schwarzschild inaccessible en temps propre effectif.

Ce dépôt généralise cette approche aux **trous noirs en rotation de Kerr** ($a = J/M \neq 0$), où la rotation brise la symétrie sphérique, étire la singularité en un anneau équatorial ($r = 0, \theta = \pi/2$) et introduit un **horizon interne de Cauchy** ($r_- = M - \sqrt{M^2 - a^2}$).

---

## 2. Résultats théoriques et numériques établis

1. **Verrouillage à l'horizon de Cauchy ($r \to r_-$) :**  
   Bien que l'axe polaire ($\theta \neq \pi/2$) paraisse géométriquement ouvert en $r = 0$ ($\Sigma = a^2\cos^2\theta > 0$), l'interférence entre les modes entrant et rétrodiffusé dans la région inter-horizons ($r_- < r < r_+$) génère une divergence oscillante du potentiel quantique $Q(r, \theta) = -\hbar^2 \frac{\Box \mathcal{R}}{\mathcal{R}}$ en $\mathcal{O}((r - r_-)^{-1})$.
2. **Double mécanisme d'obstruction :**
   - *Trajectoires génériques ($\tilde{E} \neq \Omega_H^- \tilde{L}$)* : le facteur conforme $\Omega^2(r, \theta) = 1 + Q/m^2$ change de signe une infinité de fois avant $r_-$, morcelant l'espace-temps en bandes de genre espace ($\Omega^2 < 0$) qui réfléchissent la trajectoire bohmienne.
   - *Trajectoires de corotation critique ($\tilde{E} = \Omega_H^- \tilde{L}$)* : le temps propre bohmien $\tilde{\tau} = \int \Omega\,d\tau$ diverge logarithmiquement ($a < M$) puis en $1/\epsilon$ dans le régime extrémal d'Aretakis ($a \to M$).
3. **Fenêtre de transparence superradiante ($k_- = \omega - m\Omega_H^- = 0$) :**  
   Lorsque la fréquence de la sonde coïncide avec la vitesse angulaire de l'horizon interne ($\omega = m\Omega_H^-$), les oscillations rapides s'amortissent et la divergence dominante s'annule.

---

## 3. Structure du dépôt

```text
kerr-bohm-quantum-probe/
├── README.md
├── requirements.txt
├── kerr_radial.py          # Paramètres métriques de Kerr, inversion r*(r) et potentiel de Carter
├── integrate_modes.py      # Intégrateur DOP853 en coordonnée tortue et extraction |A_out/A_in|
├── test_resonance.py       # Scan spectral autour de la fenêtre critique (k_- = 0)
└── plot_accessibility.py   # Génération des profils Q(r, θ) et Ω²(r, θ)
