# Carte de modèle — ClimateSim U-Net 64×32

## Identité

- **Nom** : ClimateSim deterministic U-Net
- **Version du code** : 0.1.0 (2026-12-06)
- **Tâche** : prévision déterministe du pas suivant (6 h) puis rollout
  autoregressif à court terme (72 h documenté, 30 jours en diagnostic).
- **Résolution** : grille équiangulaire 64×32, soit 5,625° ; pôles exclus.
- **Variables** : `t2m`, `msl`, `u10`, `v10`, `z500`, `t850`, `tp6`.
- **Paramètres** : environ 1,7 million.
- **Poids** : non versionnés (artefact généré, ignoré par Git). Le checkpoint
  est reproductible avec la configuration et la graine documentées.

## Usage prévu

- Recherche et apprentissage : comparer des architectures de prévision
  atmosphérique à basse résolution.
- Reproduction d'un pipeline complet : données, baselines, entraînement,
  évaluation pondérée par la latitude, incertitude et stabilité.
- Étude de la dégradation d'un modèle déterministe en rollout.

## Usage hors périmètre

- Prévisions officielles, alertes météo, sécurité des personnes ou des biens.
- Décisions agricoles, énergétiques, aéronautiques ou maritimes.
- Projections climatiques, scénarios CMIP6, attribution du réchauffement.
- Prévision régionale ou locale : la grille est trop grossière ; aucune
  descente d'échelle n'est incluse.
- Prévision d'extrêmes, de cyclones tropicaux ou de phénomènes convectifs :
  aucune évaluation dédiée n'est fournie et le modèle a tendance à lisser.
- Assimilation de données opérationnelle : le modèle part d'un état ERA5
  parfait, pas d'observations.

## Données d'entraînement

- ERA5 via WeatherBench 2, 6-horaire, 5,625°, 2010–2020.
- Entraînement 2010–2017 ; validation 2018–2019 ; test 2020.
- Normalisation et climatologie calculées uniquement sur l'entraînement.
- Champs statiques : masque terre-mer et géopotentiel de surface.
- Licence : données Copernicus/ERA5 ; voir [docs/data.md](docs/data.md).

Les données ne sont pas redistribuées. Le script de téléchargement exige une
acceptation explicite de la licence.

## Évaluation

Le test 2020 est disjoint et n'a servi ni à l'entraînement ni à la sélection.
Les scores sont pondérés par `cos(latitude)` et calculés par variable et par
échéance de 6 h à 72 h. Les références publiques WeatherBench 2 sont affichées
comme contexte, avec une réserve sur les heures d'initialisation.

Voir le bloc de résultats du [README](README.md#résultats-régénérés-par-script),
[reports/eval.md](reports/eval.md) et [reports/rollout.md](reports/rollout.md).
Les chiffres ne sont pas recopiés ici pour éviter qu'ils divergent du JSON
source ; `scripts/render_readme.py` régénère le résumé.

## Incertitude

Deux diagnostics seulement :

1. **Perturbations initiales** : bruit gaussien lissé, à 0,10 écart-type
   d'entraînement, 8 membres, CRPS et rapport dispersion/erreur.
2. **MC-dropout** : sonde d'incertitude épistémique à 6 h.

Aucun des deux n'est un ensemble opérationnel calibré. Le second ne représente
pas l'incertitude chaotique des conditions initiales. Les rapports
dispersion/erreur sont rapportés sans correction de calibration.

## Limites connues

- Un seul pas d'entraînement pour le run principal ; le rollout multi-pas est
  disponible mais n'a pas été validé à grande échelle.
- Une seule graine et une seule résolution ; pas d'intervalles de confiance
  sur les scores.
- Aucune contrainte de conservation de la masse ou de l'énergie. La
  précipitation est seulement bornée à zéro pendant l'évaluation.
- Pas de couplage océan, de forçage radiatif, d'aérosols, de chimie ou de
  cycle du carbone : ce n'est pas un modèle climatique.
- La dérive en rollout long est un résultat attendu, pas un bug corrigé :
  le rollout 30 jours documenté diverge physiquement (plage `t2m` non
  plausible). À 72 h, le modèle perd contre la persistance sur `t2m` et `tp6`,
  la régression linéaire locale reste meilleure sur `t2m`, `u10`, `v10` et
  `tp6`, et la climatologie saisonnière reste meilleure sur 5/7 variables.
- Le modèle apprend les biais d'ERA5 et la période 2010–2017 ; il n'est pas
  validé sur un climat plus chaud.
- L'audit des extrêmes est global et grossier : pas de catalogue de cyclones
  ou de vagues de chaleur, et le spectre zonal est un diagnostic visuel non
  calibré, pas une mesure de turbulence.

## Considérations éthiques et environnementales

- Ne pas présenter les sorties comme des prévisions officielles ou des
  projections du GIEC.
- Toujours afficher l'incertitude et la résolution grossière.
- Le calcul est volontairement petit (CPU) ; les coûts et le matériel sont
  documentés dans le [journal d'expériences](docs/experiments.md).
- Les données et checkpoints ne doivent pas être commités ; utiliser un lien
  de téléchargement ou Git LFS si un partage est nécessaire.

## Licence

Code MIT. Les poids, s'ils sont publiés, doivent être accompagnés de cette
carte de modèle et de la licence des données utilisées. Les données ERA5 ne
sont pas couvertes par la licence MIT du code.
