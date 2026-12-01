Kerr Bohmian Quantum Probe (kerr-bohm-quantum-probe)
Auteur : Xioranne Lessard — Axiômes BaseLabs
Domaine : Relativité générale, mécanique quantique bohmienne relativiste, métrique de Kerr, séparation de Carter
Statut : Modèle analytique et solveur numérique inter-horizons ($r_- < r < r_+$)
1. Problématique scientifique
Ce dépôt étudie une extension, au cas de Kerr, d'une approche Madelung–Bohm appliquée à la propagation quantique en géométrie courbe.
Pour un trou noir de Kerr sous-extrémal ($0 \le a < M$), la région inter-horizons est paramétrée par
[ r_- < r < r_+, \qquad r_\pm=M\pm\sqrt{M^2-a^2}, ]
avec une coordonnée tortue choisie telle que
[ r_* \to -\infty \quad (r\to r_+), \qquad r_* \to +\infty \quad (r\to r_-). ]
Le dépôt construit un solveur radial fondé sur la séparation de Carter, une inversion logarithmique de $r_*(r)$ près des horizons et une évaluation analytique du facteur conforme bohmien.
Les propriétés physiques annoncées ci-dessous constituent des hypothèses numériques à tester par le protocole, et ne doivent pas être considérées comme démontrées par la seule présence du code.
2. Hypothèses et observables testés
2.1 Comportement près de l'horizon interne
On teste, à partir du profil calculé,
[ \frac{|Q|}{m^2} \propto \epsilon_-^{-1}, \qquad \epsilon_-=r-r_-, ]
par une régression log-log de la forme
[ \log(|Q|/m^2)
\alpha+p\log(\epsilon_-). ]
La pente attendue si cette loi est effectivement réalisée est
[ p\simeq -1. ]
Le dépôt fournit estimate_cauchy_divergence_slope() pour effectuer cette estimation sur une fenêtre asymptotique explicitement sélectionnée.
2.2 Facteur conforme et temps propre effectif
Le facteur étudié est
[ \Omega^2(r,\theta)=1+\frac{Q(r,\theta)}{m^2}. ]
Le solveur calcule également le temps propre effectif radial
[ \widetilde{\tau}
\int \sqrt{\max(\Omega^2,0)},dr_*. ]
La fonction compute_bohmian_proper_time() fournit l'intégrale cumulée et sa valeur finale sur le domaine effectivement intégré.
Important : une augmentation numérique de cette intégrale ne constitue pas à elle seule une preuve d'une divergence logarithmique. Une loi asymptotique doit être ajustée et comparée sur plusieurs fenêtres de coupure.
2.3 Résonance interne
On examine également
[ k_-=\omega-m\Omega_H^-. ]
Le régime critique $k_-\simeq0$ est traité séparément : la projection en ondes planes devient singulière et le code bascule alors vers une base affine ${1,r_*}$.
Cette bascule est un traitement numérique du problème de projection ; elle ne constitue pas, à elle seule, une démonstration de l'annulation d'une divergence physique.
3. Structure du dépôt
kerr-bohm-quantum-probe/
├── README.md
├── LICENSE
├── requirements.txt
├── kerr_radial.py          # Paramètres de Kerr, inversion r*(r), potentiel de Carter
├── integrate_modes.py      # Intégration DOP853, Wronskien, modes et facteur conforme
├── test_resonance.py       # Scan spectral autour de k_- = 0
├── plot_accessibility.py   # Profils Q(r,θ) et Ω²(r,θ)
└── compare_mass_effect.py  # Comparaison de l'effet d'une masse scalaire μ > 0
4. Exécution rapide
Créer un environnement Python puis installer les dépendances :
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
Sous Windows PowerShell :
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Les cinq scripts exécutables du dépôt peuvent ensuite être lancés avec :
python kerr_radial.py
python integrate_modes.py
python test_resonance.py
python plot_accessibility.py
python compare_mass_effect.py
Valeurs numériques de référence
Les valeurs de référence doivent être celles effectivement produites par les versions exécutées des scripts. Elles ne sont pas codées arbitrairement dans ce README.
Après exécution, conserver les sorties stdout et les figures avec les paramètres utilisés. Pour une comparaison reproductible, noter au minimum :
$M$, $a$, $\omega$, $l$, $m$, $\mu$ ;
k_plus et k_minus ;
wronskian_drift ;
reflection_ratio lorsque la base plane est applicable ;
la pente log-log estimée par estimate_cauchy_divergence_slope() ;
la valeur finale et, si disponible, les valeurs cumulées de compute_bohmian_proper_time().
Aucune valeur numérique non produite par le code ne doit être présentée comme un résultat de référence.
5. Contrats numériques
Inversion de $r_*$
L'inversion près des horizons est réalisée en variables logarithmiques :
[ u=\ln(r-r_-) ]
sur la branche interne et
[ v=\ln(r_+-r) ]
sur la branche externe.
Les quantités eps_minus et eps_plus sont conservées explicitement afin que les calculs sensibles à la proximité des horizons ne dépendent pas de la représentation directe de r en float64.
Intégration
L'équation radiale est intégrée avec scipy.integrate.solve_ivp et la méthode DOP853.
Le Wronskien numérique est suivi comme diagnostic de conservation :
[ W_{\rm flux}
\operatorname{Im}(\psi^\partial_{r_}\psi). ]
Régime $k_-\simeq0$
Pour
abs(k_minus) < 1e-6
la projection en ondes planes est remplacée par une représentation affine locale.
6. Limites
Le dépôt traite le cas sous-extrémal $0\le a<M$. Le cas exactement extrémal $a=M$ n'est pas intégré par KerrParameters.
La constante de séparation de Carter utilisée ici est une approximation perturbative en $c^2=a^2(\omega^2-\mu^2)$ ; elle ne doit pas être présentée comme la valeur exacte générale des valeurs propres sphéroïdales.
Le facteur conforme est évalué sur une construction radiale et, sauf activation explicite de include_angular_term, ne contient pas la contribution angulaire complète.
Une divergence observée sur une fenêtre numérique finie doit être distinguée d'une divergence asymptotique mathématique.
La résonance $k_-=0$ nécessite une analyse spécifique ; la bascule de base numérique ne prouve pas à elle seule une « transparence » physique.
Les affirmations physiques doivent être séparées des diagnostics numériques et des hypothèses de modèle.
7. Licence
Voir LICENSE.
