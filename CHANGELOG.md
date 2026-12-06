# Changelog

## 0.1.0 — 2026-12-06

### Ajouté

- Téléchargement borné WeatherBench 2 / ERA5 5,625°, 2010–2020, avec
  acceptation explicite de la licence.
- Découpage temporel strict entraînement/validation/test, normalisation et
  climatologie calculées sur l'entraînement uniquement.
- Baselines persistance, climatologie saisonnière et régression linéaire
  locale par cellule.
- U-Net déterministe avec longitude périodique, latitude répliquée,
  pondération par la latitude et sortie résiduelle.
- Entraînement 1 pas et support d'un rollout multi-pas (`train.rollout_steps`).
- Évaluation 2020 : RMSE et ACC par variable et échéance, comparaison aux
  baselines et aux fichiers de référence WeatherBench 2.
- Diagnostics probabilistes : ensemble de perturbations initiales avec CRPS
  et rapport dispersion/erreur ; sonde MC-dropout à 6 h.
- Sonde de stabilité 30 jours : croissance de l'erreur, dérive de moyenne
  globale et bornes physiques.
- Tests synthétiques pour les splits, la normalisation, les métriques, le
  padding sphérique, la loss, le rollout et le rapport.
- CI GitHub Actions, ruff, README, carte de modèle, journal d'expériences.

### Explicitement non revendiqué

- Prévision opérationnelle, alertes ou décisions de sécurité.
- Projection climatique, scénario CMIP6 ou généralisation à un climat plus
  chaud.
- Ensemble probabiliste calibré, diffusion ou assimilation de données.
- Descente d'échelle, tableau de bord web ou animation interactive.

### Résultats du run 0.1.0

- 6 h : U-Net devant les trois baselines sur les sept variables.
- 72 h : U-Net devant la persistance sur 5/7 variables ; pertes documentées
  sur `t2m` et `tp6`. La régression linéaire locale reste devant le U-Net sur
  `t2m`, `u10`, `v10` et `tp6` ; la climatologie saisonnière reste devant sur
  5/7 variables.
- Rollout 30 jours : divergence physiquement non plausible, rapportée comme
  échec de stabilité.
- Détails régénérés dans le [README](README.md) et
  [reports/eval.md](reports/eval.md).

### Limites connues

- Une seule graine, une seule résolution et un seul run principal.
- Les extrêmes sont lissés : ratio d'amplitude 0,83 (`t2m`) et 0,71 (`z500`)
  dans l'audit des queues.
- Les rollouts longs dérivent ; le diagnostic le documente sans le corriger.
- Les poids ne sont pas distribués dans le dépôt.
