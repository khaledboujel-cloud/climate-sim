# AI Climate Simulator — prévision déterministe WeatherBench 2

Un petit système d'apprentissage automatique qui apprend la dynamique
atmosphérique à partir de réanalyse ERA5 à basse résolution, puis prévoit
l'évolution du temps par enchaînement autoregressif. Chaque score est comparé à
la persistance, à la climatologie et à une régression linéaire ; les limites
sont documentées avec les résultats.

> **Ce n'est pas un service météo et ce n'est pas un modèle climatique.** Les
> sorties ne doivent pas servir à des alertes, des décisions de sécurité ou des
> projections de réchauffement. Voir les services météorologiques nationaux et
> le GIEC pour ces usages.

## Résultats régénérés par script

Les chiffres ci-dessous sont produits par
[`scripts/evaluate.py`](scripts/evaluate.py) et
[`scripts/rollout.py`](scripts/rollout.py), puis injectés dans ce README par
[`scripts/render_readme.py`](scripts/render_readme.py). Le jeu de test 2020 n'a
jamais servi à l'entraînement ni au réglage.

<!-- RESULTS:START -->
**Entraînement** : 1,763,815 paramètres, meilleure époque 13, loss de validation `0.031452`. Test 2020 : 1452 états initiaux, 7 variables, 6 h → 72 h.

### RMSE à 6 h et 72 h

| Variable | persistance 6 h | U-Net 6 h | persistance 72 h | U-Net 72 h | Δ vs persistance |
| --- | ---: | ---: | ---: | ---: | ---: |
| t2m (K) | 2.526 | 0.878 | 2.624 | 3.531 | -34.6% |
| msl (Pa) | 245.567 | 91.169 | 854.851 | 707.232 | +17.3% |
| u10 (m s-1) | 1.487 | 0.741 | 4.365 | 3.858 | +11.6% |
| v10 (m s-1) | 1.802 | 0.749 | 4.956 | 3.941 | +20.5% |
| z500 (m2 s-2) | 220.055 | 105.834 | 923.756 | 721.425 | +21.9% |
| t850 (K) | 1.193 | 0.773 | 3.996 | 3.406 | +14.8% |
| tp6 (mm/6h) | 0.910 | 0.550 | 1.724 | 2.060 | -19.5% |

À 72 h, le U-Net bat la persistance sur **5/7** variables. La climatologie saisonnière reste meilleure sur 5/7 variables et la régression linéaire locale reste meilleure sur 4/7 variables à cette échéance. Les variables où le U-Net perd sont conservées et le tableau complet des baselines est dans [reports/eval.md](reports/eval.md).

### Contrôle probabiliste à 72 h

| Variable | CRPS ensemble | dispersion / RMSE |
| --- | ---: | ---: |
| t2m | 2.004 | 0.461 |
| msl | 376.261 | 0.429 |
| u10 | 2.050 | 0.481 |
| v10 | 2.097 | 0.491 |
| z500 | 393.767 | 0.467 |
| t850 | 1.957 | 0.502 |
| tp6 | 0.748 | 0.437 |

Ensemble de 8 membres sur 363 états (un sur 4) avec des perturbations initiales lissées ; diagnostic non calibré, pas une prévision d'ensemble opérationnelle.

### Stabilité à 30 jours

- Valeurs finies : **True** ; physiquement plausible : **False** ; plage globale de `t2m` : **-174.1–797.2 K**.
- Verdict : finite but physically implausible rollout; the one-step model diverges.
- RMSE à 30 jours (`t2m`) : U-Net `73.64 K`, persistance `4.13 K`.
- RMSE à 30 jours (`z500`) : U-Net `12184.9 m² s⁻²`, persistance `1162.7 m² s⁻²`.
- Un rollout fini, même physiquement non plausible, n'est pas une preuve de stabilité climatique ; la dérive et les biais de la dernière semaine sont dans [reports/rollout.md](reports/rollout.md).

Scores détaillés, courbes et cartes : [reports/eval.md](reports/eval.md), [reports/rollout.md](reports/rollout.md), `reports/figures/`.
<!-- RESULTS:END -->

## Ce que le dépôt contient

| Élément | État |
| --- | --- |
| Pipeline ERA5 / WeatherBench 2 5,625° | Téléchargement borné, découpage temporel strict, normalisation apprise sur l'entraînement |
| Baselines | Persistance, climatologie saisonnière, régression linéaire locale |
| Modèle déterministe | U-Net avec padding longitude circulaire et loss pondérée par la latitude |
| Rollout | Entraînement multi-pas disponible, évaluation autoregressive 6 h → 72 h |
| Incertitude | Ensemble de perturbations initiales + sonde MC-dropout, CRPS et rapport dispersion/erreur |
| Évaluation | RMSE et ACC pondérés par la latitude, par variable et par échéance ; audit des queues extrêmes ; spectre zonal ; références WB2 publiques |
| Stabilité | Sonde de rollout 30 jours, dérive de la moyenne globale, bornes physiques |
| Tests | Découpage sans fuite, normalisation, métriques, padding sphérique, loss, rapport |
| Documentation | [Carte de modèle](MODEL_CARD.md), [données](docs/data.md), [journal d'expériences](docs/experiments.md) |

## Données

Source : archive publique **WeatherBench 2 / ERA5** à 5,625° (grille 64×32),
6-horaire, 2010–2020. Sept variables dynamiques (`t2m`, `msl`, `u10`, `v10`,
`z500`, `t850`, `tp6`) et deux champs statiques (`lsm`, `z_surface`).

- **Entraînement** : 2010–2017
- **Validation** : 2018–2019
- **Test** : 2020, année d'évaluation officielle WeatherBench 2
- Aucun échantillon aléatoire : les données météo sont autocorrélées dans le
  temps. La dernière entrée d'un split est exclue lorsque sa cible appartient
  au split suivant.

ERA5 est une donnée Copernicus ; sa licence s'applique. Le fichier NetCDF
(environ 0,9 Go) et les checkpoints ne sont pas versionnés. Voir
[docs/data.md](docs/data.md) pour les unités, la provenance et la licence.

## Installation

Python 3.11 ou 3.12, PyTorch, xarray, dask, matplotlib et cartopy.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv/Scripts/activate
python -m pip install -e ".[dev]"
```

## Reproduction

```bash
# 1. Télécharger le sous-ensemble borné (lire la licence avant)
python scripts/download_wb2.py --accept-license
python scripts/download_reference.py

# 2. Entraîner le U-Net déterministe
python scripts/train.py

# 3. Évaluer sur 2020 face aux trois baselines
python scripts/evaluate.py

# 4. Sonde de stabilité à 30 jours (diagnostic, pas une projection)
python scripts/rollout.py

# 5. Régénérer le bloc de résultats de ce README depuis les JSON
python scripts/render_readme.py
```

Sans installation éditable, préfixer les commandes par `PYTHONPATH=src`.
Tous les scripts écrivent leurs artefacts dans `reports/` ; les checkpoints
vont dans `checkpoints/` et sont ignorés par Git.

## Méthode

### Pipeline

1. Téléchargement d'un sous-ensemble borné depuis le Zarr public WeatherBench 2,
   avec variables sélectionnées et coordonnées explicites.
2. Normalisation par variable à partir des **années d'entraînement uniquement**.
3. Découpage temporel par année, avec exclusion de la cible frontière.
4. Climatologie jour-de-l'année × créneau 6 h, apprise sur l'entraînement.
5. Chargement en tenseurs `(canal, latitude, longitude)` ; les champs statiques
   sont concaténés aux variables dynamiques.

### Modèle

U-Net à 1,7 M de paramètres environ : blocs convolutifs, `GroupNorm`, `SiLU`,
connexions résiduelles. La longitude est étendue de façon **circulaire** ; la
latitude est étendue par **réplication** pour ne pas mélanger les pôles. La
sortie est un incrément ajouté à l'état courant. La loss est une erreur
quadratique moyenne pondérée par `cos(latitude)` et normalisée par variable.

L'entraînement peut utiliser un rollout de plusieurs pas (`train.rollout_steps`)
pour limiter l'accumulation d'erreurs ; le run principal documenté utilise le
réglage indiqué dans [configs/default.yaml](configs/default.yaml).

### Évaluation

- RMSE et biais pondérés par la latitude, par variable et par échéance ;
- ACC (corrélation des anomalies par rapport à la climatologie) ;
- comparaison aux scores publics WeatherBench 2 à 6 h, avec la réserve que WB2
  utilise les initialisations 00/12 UTC alors que notre test garde 00/06/12/18 ;
- CRPS et rapport dispersion/erreur pour deux diagnostics d'ensemble ;
- rollout 30 jours : valeurs finies, plage de température, dérive de moyenne
  globale et croissance de l'erreur.

## Résultats et honnêteté scientifique

Les résultats complets sont dans [reports/eval.md](reports/eval.md),
[reports/rollout.md](reports/rollout.md) et les figures de
`reports/figures/`. La carte de modèle précise les usages prévus et les
limites. En résumé :

- un modèle appris sur le passé ne sait pas extrapoler des niveaux de CO2 jamais
  observés ; aucune projection climatique n'est revendiquée ;
- les extrêmes ont tendance à être lissés par une régression déterministe ;
- l'ensemble de perturbations initiales est un diagnostic, pas un ensemble
  opérationnel calibré ;
- les rollouts longs exposent la croissance d'erreur et la dérive ; un rollout
  fini n'est pas une preuve de stabilité climatique ;
- aucun schéma de conservation, d'assimilation de données ou de couplage
  océan-atmosphère n'est implémenté.

## Tests et intégration continue

```bash
ruff check .
pytest -q
```

Les tests utilisent des données synthétiques et ne téléchargent rien. Ils
couvrent notamment l'absence de fuite temporelle, la normalisation
train-only, les métriques sur cas calculables à la main, le padding
périodique, la pondération de la loss et la génération du rapport. La CI
[GitHub Actions](.github/workflows/ci.yml) installe PyTorch CPU, lance
`ruff check .` et `pytest -q`.

## Licence et citation

Code sous licence MIT ([LICENSE](LICENSE)). Les données ERA5/WeatherBench 2
restent soumises à leurs licences respectives ; les checkpoints ne sont pas
distribués dans le dépôt. Voir [MODEL_CARD.md](MODEL_CARD.md) et
[docs/data.md](docs/data.md).

Référence principale des données : Rasp et al., *WeatherBench 2: A Benchmark
for the Next Generation of Data-Driven Global Weather Models*, JAMES, 2024.
