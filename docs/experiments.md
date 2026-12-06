# Journal d'expériences

Les chiffres du README sont générés par script ; ce journal garde le contexte,
les erreurs et les décisions, y compris celles qui n'ont pas fonctionné.

## Matériel

- Windows 11, Git Bash.
- CPU : 13th Gen Intel Core i7-13700H (14 threads logiques).
- RAM : 16 Go.
- **Pas de GPU CUDA** : PyTorch 2.15.0+cpu. Le run est volontairement petit.
- Python 3.12, venv local.

## 2026-12-06 — Pipeline de données

- Téléchargement borné 2010–2020, 7 variables dynamiques + 2 statiques, grille
  64×32, 6-horaire.
- 16 072 pas de temps ; fichier NetCDF d'environ 0,92 Go.
- Découpage vérifié : 11 687 / 2 919 / 1 463 échantillons.
- La frontière de split est exclue si la cible change d'année.
- Les scores de référence publics WB2 ont été ajoutés via
  `scripts/download_reference.py`.

## 2026-12-06 — Smoke test et mesure CPU

- Un premier run d'une époque a servi à mesurer le coût avant de lancer le run
  complet : environ **3 min 40 s par époque** avec 8 threads et batch 32.
- Le checkpoint de smoke n'est pas utilisé pour les résultats ; il est ignoré
  par Git.
- Le réglage final utilise 14 threads et 14 époques maximum, avec arrêt précoce
  sur la loss de validation (patience 5).

## Erreurs corrigées

1. **Agrégation des métriques** : la première version de l'évaluation moyennait
   le RMSE et le biais sur les canaux avant de les stocker. Les courbes par
   variable et le tableau de rapport étaient donc faux. Correction : stockage
   par canal (`weighted_rmse(...).sum(axis=0)`), puis division par le nombre
   d'échantillons ; test de régression ajouté.
2. **Cible de test mal formée** : le premier test de la loss construisait un
   tenseur `(1, 2, 1, 2)` au lieu de `(1, 1, 2, 2)`. Le test a été corrigé,
   pas la loss.
3. **Padding** : le padding latitude/longitude a été testé séparément. La
   longitude est circulaire, la latitude est répliquée ; un `circular` global
   aurait mélangé les pôles.
4. **Formes des ensembles** : le premier smoke test de l'évaluation a trouvé
   deux erreurs de transposition, une dans le tenseur de vérité du MC-dropout
   et une dans la dimension des membres de l'ensemble de perturbations. Le
   smoke test à 64 états a été relancé après correction ; ce sont des erreurs
   de forme, pas des résultats scientifiques.
5. **Comparaison linéaire à 72 h** : le README et la carte de modèle
   affirmaient que la régression linéaire locale battait le U-Net sur les sept
   variables. Le JSON montre 4/7 (`t2m`, `u10`, `v10`, `tp6`). Les textes sont
   corrigés et `render_readme.py` calcule désormais cette phrase depuis le
   JSON pour éviter une nouvelle dérive.

## Run principal

- Checkpoint : `checkpoints/climatesim.pt`, 1 763 815 paramètres.
- 14 époques effectuées, meilleure époque 13, loss de validation
  `0,031452` (RMSE quadratique normalisée, pondérée par la latitude).
- Départ du processus : 13:51:35 ; checkpoint écrit : 14:26:44, soit environ
  **35 minutes** sur le CPU décrit ci-dessus, chargement des données inclus.
- Batch 32, AdamW, lr 1e-3, `ReduceLROnPlateau`, gradient clipping 1,0.
- Le smoke test à 64 états a validé le chemin complet avant le run final ;
  les chiffres finaux ne viennent que du checkpoint final.

## Résultat final — 2020

- **6 h** : U-Net nettement meilleur que les trois baselines sur les sept
  variables. Exemples : `t2m` RMSE 0,878 K contre 2,526 K (persistance) et
  `z500` 105,8 contre 220,1 m² s⁻².
- **72 h** : U-Net meilleur que la persistance sur 5/7 variables (`msl`, `u10`,
  `v10`, `z500`, `t850`). Il perd sur `t2m` (3,531 contre 2,624 K) et `tp6`
  (2,060 contre 1,724 mm/6h). La **régression linéaire locale bat encore le
  U-Net sur 4/7 variables** (`t2m`, `u10`, `v10`, `tp6`) ; le U-Net la devance
  sur `msl`, `z500` et `t850`. La climatologie saisonnière reste aussi devant
  le U-Net sur 5/7 variables (`t2m`, `u10`, `v10`, `t850`, `tp6`). Ce n'est pas
  caché par une moyenne globale et c'est un échec du modèle déterministe en
  rollout.
- **ACC 72 h** : `t2m` 0,451 (persistance 0,440), `z500` 0,648 (0,398).
- **Queues extrêmes à 72 h** : ratio d'amplitude 0,829 pour `t2m` et 0,705
  pour `z500` ; les extrêmes sont donc lissés, conformément au comportement
  attendu d'une régression déterministe.
- **Ensemble initial** : dispersion/erreur 0,43–0,50 à 72 h, donc
  sous-dispersé. Le CRPS `t2m` est 2,004 K. L'ensemble n'est pas calibré.
- **MC-dropout** : dispersion quasi nulle ; ce n'est pas une mesure de
  l'incertitude chaotique.

## Résultat final — stabilité 30 jours

Le rollout 30 jours est **fini mais physiquement non plausible** : `t2m`
sort de l'intervalle -174 à 797 K et le biais de moyenne globale atteint
+14,7 à +23,7 K selon la saison. À 30 jours, le RMSE `t2m` du U-Net est
73,6 K contre 4,1 K pour la persistance. C'est un échec de stabilité, pas un
résultat climatique.

Interprétation : l'entraînement 1 pas ne suffit pas pour un rollout long.
Les pistes sont le rollout fine-tuning (`train.rollout_steps > 1`), une
régularisation/contrainte physique, ou un modèle entraîné explicitement à
corriger sa propre dérive. Aucune n'est revendiquée comme validée ici.

## Ce qui n'a pas été fait

- CMIP6, scénarios de forçage futur, test hors distribution climatique.
- Diffusion probabiliste (GenCast) ou ensemble calibré.
- Downscaling régional, assimilation de données, couplage océan.
- Tableau de bord web et cartes interactives.

Ces absences sont explicites dans le README et la carte de modèle ; elles ne
sont pas remplacées par des extrapolations.

## Idées non implémentées (et pourquoi)

- **Diffusion probabiliste (type GenCast)** : coûteuse sur CPU et nécessite un
  entraînement dédié ; l'ensemble de perturbations initiales sert de diagnostic
  intermédiaire, sans revendication de calibration.
- **GraphCast / GNN sphérique** : hors budget de calcul pour ce premier
  palier ; le U-Net à 64×32 est le contrôle de base.
- **CMIP6 et forçage futur** : un modèle entraîné sur 2010–2017 n'a aucune
  compétence démontrée hors distribution. Sans expérience dédiée, toute
  projection serait trompeuse.
- **Downscaling** : aucune donnée haute résolution appariée n'est incluse.
- **Tableau de bord web** : les figures statiques et les GIF suffisent pour ce
  palier ; un tableau de bord pourra venir après validation des scores.

## Diagnostics ajoutés pendant le run

- **Audit des queues** : à 72 h, sélection par état initial des 5 % de plus
  grandes anomalies absolues de `t2m` et `z500`, puis rapport entre l'amplitude
  prévue et l'amplitude observée. Un ratio < 1 signale un lissage.
- **Spectre zonal** : spectre de puissance de `t2m` à 72 h, ERA5 contre U-Net,
  pour visualiser la perte de petite échelle. Ce n'est pas une mesure
  turbulente calibrée.
- **Rollout 30 jours** : quatre départs saisonniers 2020, erreurs, dérive de
  moyenne globale, valeurs finies. Aucune compétence climatique n'en est
  déduite.

## Règle de lecture

Un résultat négatif est un résultat. Si le U-Net perd contre la persistance à
certaines échéances ou certaines variables, le tableau et le README doivent le
montrer. Aucun score n'est sélectionné sur le test 2020.
