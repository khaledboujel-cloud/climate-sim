# Données : WeatherBench 2 / ERA5 à 5,625°

## Source

- **Réanalyse** : ERA5 (Copernicus Climate Change Service), distribuée par
  WeatherBench 2.
- **Objet GCS** :
  `gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr`
- **Scores de référence publics** :
  `gs://weatherbench2/benchmark_results/` (fichiers `*_vs_era5_64x32_2020.nc`).
- **Licence ERA5** : <https://cds.climate.copernicus.eu/licences>. Vérifier la
  licence et les conditions d'attribution avant tout usage, y compris
  commercial.
- **Article** : Rasp et al., *WeatherBench 2: A Benchmark for the Next
  Generation of Data-Driven Global Weather Models*, JAMES, 2024,
  <https://doi.org/10.1029/2023MS004019>.

## Sous-ensemble téléchargé

`scripts/download_wb2.py --accept-license` télécharge uniquement 2010–2020,
à 6 h, sur la grille 64×32. Le fichier produit fait environ 0,9 Go et n'est
pas versionné.

| Propriété | Valeur |
| --- | --- |
| Grille | 64 longitudes × 32 latitudes, 5,625° |
| Latitude | -87,1875° à 87,1875° ; pôles exclus |
| Longitude | 0° à 354,375°, périodique |
| Temps | 2010-01-01 00:00 → 2020-12-31 18:00, pas de 6 h |
| Échantillons | 16 072 pas de temps |
| Canaux dynamiques | 7 |
| Canaux statiques | 2 |

### Variables dynamiques

| Nom | Description | Unité native |
| --- | --- | --- |
| `t2m` | température à 2 m | K |
| `msl` | pression moyenne au niveau de la mer | Pa |
| `u10` | composante u du vent à 10 m | m s⁻¹ |
| `v10` | composante v du vent à 10 m | m s⁻¹ |
| `z500` | géopotentiel à 500 hPa | m² s⁻² |
| `t850` | température à 850 hPa | K |
| `tp6` | précipitation totale accumulée sur 6 h | m |

`tp6` est stockée en mètres dans le NetCDF et affichée en mm/6h dans les
rapports (`1 m = 1000 mm`). Aucune transformation logarithmique n'est
appliquée.

### Variables statiques

| Nom | Description | Unité native |
| --- | --- | --- |
| `lsm` | masque terre-mer | 0–1 |
| `z_surface` | géopotentiel de surface | m² s⁻² |

## Découpage temporel

| Split | Années | Échantillons | Usage |
| --- | --- | --- | --- |
| Entraînement | 2010–2017 | 11 687 | ajustement des poids, moyenne, écart-type, climatologie |
| Validation | 2018–2019 | 2 919 | sélection du meilleur checkpoint, arrêt précoce |
| Test | 2020 | 1 463 | évaluation finale uniquement ; 1 452 états utilisables pour un rollout de 72 h |

Les indices sont **contigus** et jamais mélangés aléatoirement. Pour une paire
`(entrée, cible)`, les deux timestamps doivent appartenir au même split. La
dernière entrée d'un split est donc exclue lorsque sa cible tombe dans l'année
suivante. Pour un rollout multi-pas, `WeatherData.rollout_indices` vérifie que
la cible finale reste dans le split.

## Normalisation et climatologie

- Moyenne et écart-type pondérés par `cos(latitude)`, calculés sur les seules
  années d'entraînement.
- Climatologie `jour de l'année × créneau 6 h` (366 × 4), également sur
  l'entraînement.
- Les années de validation et de test ne participent ni aux statistiques ni au
  choix du modèle.
- La pondération par la latitude est appliquée à la loss, aux métriques et aux
  moyennes globales. Une cellule polaire pèse donc beaucoup moins qu'une
  cellule équatoriale.

## Scores de référence WeatherBench 2

`scripts/download_reference.py` récupère les fichiers publics :

- `persistence_vs_era5_64x32_2020.nc`
- `climatology_vs_era5_64x32_2020.nc`
- `hres_vs_era5_64x32_2020.nc`

Ces scores officiels utilisent les initialisations 00/12 UTC. Notre test
conserve 00/06/12/18 UTC afin d'utiliser toutes les données disponibles ; la
comparaison est donc contextuelle et non un classement strict. Nos propres
baselines sont recalculées sur exactement notre jeu de test.

## Ce qui n'est pas inclus

- Aucune donnée CMIP6 ni scénario de forçage futur.
- Aucune donnée d'observation in situ, aucune assimilation.
- Aucun downscaling régional.
- Les fichiers NetCDF/Zarr, checkpoints et logs ne sont pas versionnés.
  Le `.gitignore` exclut `data/`, `*.nc`, `*.pt` et `*.log` ; les figures de
  diagnostic de `reports/figures/` restent versionnées pour la lecture du
  README.

## Vérifications

```bash
python scripts/download_wb2.py --accept-license
python scripts/download_reference.py
pytest -q
```

Le téléchargement échoue volontairement sans `--accept-license` : la licence
ERA5 doit être lue et acceptée explicitement.
