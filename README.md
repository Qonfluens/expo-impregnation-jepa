# expo-impregnation-jepa

**Plonger des individus simulés dans un exposome pour prédire leur imprégnation : d'abord le mulot, ensuite l'humain.**

Prototype de recherche de [Qonfluens](https://github.com/Qonfluens). On met au point, sur le mulot (*Apodemus sylvaticus*), une méthode qui place des individus simulés dans un paysage exposé aux produits phytopharmaceutiques et en déduit leur imprégnation :

**modèle individu-centré de déplacement** (MULOT, simplifié) → **modèle PBK** (conventions de [rPBK](https://github.com/Qonfluens/rPBK)) → **biomarqueur kératinique** (poils), avec une **représentation auto-supervisée JEPA** du contexte paysager, branchée sur un GLM bayésien censuré (Stan).

- **Pourquoi le mulot** : il vit dans les mêmes paysages traités que les riverains et porte le même type de biomarqueur (le poil, comme le cheveu). Son comportement est assez simple pour être simulé de façon crédible, et la « vérité » y est contrôlable. Le comportement humain est beaucoup plus compliqué.
- **Où l'on va** : la même architecture avec des agents humains (populations synthétiques, agendas), un PBPK humain avec compartiment cheveu et le *reverse dosing* depuis la biosurveillance. C'est une démarche **Une seule santé**, transversale faune–humain. Ce dépôt ne contient **aucune donnée humaine** ; la transposition n'y est pas réalisée.

**Toutes les données sont simulées** (paysages et substances synthétiques).

## Contenu du dépôt

| Dossier | Rôle |
|---|---|
| `generate.py`, `impregnation/`, `config/` | Générateur : paysages à 1 m → nids → déplacement nocturne → exposition externe → PBK intestin → central → poil → concentration censurée (LOD) |
| `learn/` | Apprentissage : JEPA (PyTorch, CPU) → GLM censuré (Stan), comparé aux buffers MIND et à un CNN supervisé. Voir [`learn/README.md`](learn/README.md) et [`learn/RESULTS.md`](learn/RESULTS.md) |
| `R/` | Ponts vers rPBK (contrôle croisé du PBK) et spacemodR (vrais paysages) |
| `tools/` | Contrôles des sorties, conversion d'un site MULOT/GAMA en bloc |

Les outils frères (rPBK, spacemodR, MULOT) sont facultatifs. Ils sont cherchés via `RPBK_PATH`, `SPACEMODR_PATH`, `MULOT_PATH`, puis à côté du dépôt ; à défaut, le prototype utilise ses propres équivalents.

# Générateur de données synthétiques (v0.2)

Chaîne : **paysage à 1 m** (synthétique, export spacemodR ou site MULOT) → **nids** → **déplacement nocturne** (MULOT simplifié, ou rejeu de vraies trajectoires MULOT/GAMA) → **exposition externe** → **PBK** intestin → central → poil → **concentration dans les poils**, avec censure analytique (LOD).

## Lancer

```bash
python3 generate.py                      # 8 blocs x 250 individus, 30 nuits à partir du 1er mai 2016, graine fixée
python3 tools/check_outputs.py           # contrôles + comparaison à la littérature
python3 generate.py --n-per-block 50 --nights 10 --out data/petit
python3 generate.py --no-r               # sans R (sorties identiques octet pour octet)
python3 generate.py --pbk-backend rpbk   # concentrations finales calculées par rPBK (plus lent)
python3 generate.py --patch-px 64        # patch plus petit (64 m)
```

Dépendances : `numpy`, `scipy` (`requirements.txt`). Optionnel : R avec `rPBK` (contrôle croisé), et `spacemodR`, `terra`, `sf` (export de vrais paysages).

Mesures sur ce poste pour 2 000 individus et 30 nuits :
- temps : **28 s avec R** (le contrôle rPBK compte pour 2,5 s ; la détection de R tourne en parallèle du calcul), environ 21 s sans ;
- mémoire : 1,3 Go au maximum ;
- disque : `patches.npy` 376 Mo (float16), `trajectories.npy` 44 Mo.

Tous les paramètres sont dans `config/default.json`, et la configuration effectivement utilisée est recopiée dans `data/config_used.json`. Chaque étape tire dans son propre flux aléatoire.

## Sorties (`data/`)

| Fichier | Contenu |
|---|---|
| `patches.npy` | `float16 [N, 6, 128, 128]` : **pixels de 1 m**, fenêtre de 128 m centrée sur le nid. Elle contient 100 % des heures actives des femelles et 99,7 % de celles des mâles (moitié de fenêtre à 64 m ; à 32 m, seulement 40 % pour les mâles). Canaux : `hs`, `hedge` (0/1), `ppp_obs` (dépôt observé : bruit gaussien + biais local log-normal), `log_resist` (routes), `distract_1`, `distract_2` (champs aléatoires indépendants de tout). Valeur 0 hors de la tuile. Moyenne et écart-type dans `patch_channels.json`. |
| `trajectories.npy` | `float32 [N, 24 x nuits, 8]`, une valeur par heure d'horloge à partir de midi du premier jour. Canaux : `x_rel_m`, `y_rel_m`, `hs`, `hedge`, `active`, `ext_deposit`, `c_central`, `c_hair`. Les heures de nuit font la moyenne des pas de 10 min entre crépuscule et aube civils ; les autres heures sont passées au nid. C'est la vue cible de la JEPA. |
| `metadata.csv` | `id`, `mulot_id` (rejeu), `block` (validation croisée par bloc spatial), `species`, `sex`, `nest_x_m`, `nest_y_m`, `hs_nest`, `substance`, `logKow`, `logKoa`, `DT50_days`, buffers MIND `habitat_area_m2_r`, `hedge_length_m_r`, `ppp_obs_mean_r`, `organic_ratio_r` (r = 20, 100, 500 m), indicateurs de déplacement (`mean_dist_night_m`, `max_dist_nest_m`, `home_range_ha`, `mean_step_10min_m`, `share_steps_moving`, `share_steps_pause`, `returns_per_night`), `ext_exposure_mean`, `ke_per_h`, `khair_per_h`, **`log_conc_true`**, **`log_conc_obs`**, **`is_censored`**, **`lod`**. |
| `substances.csv`, `blocks.csv`, `run_summary.json` | substances, descripteurs des blocs, outils détectés, contrôle rPBK, temps de calcul |

Conventions :
- log népérien ; si `is_censored = 1`, alors `log_conc_obs = log(lod)` (censure à gauche) ;
- unités arbitraires (« ng/g-équivalent ») ; la LOD est le quantile à 25 % par substance, puis elle varie d'un échantillon à l'autre (log-normale, écart-type 0,2).

**Buffers et patch.** Avec des pixels de 1 m, le patch (128 m) couvre le domaine vital, mais plus le buffer de 500 m. Les buffers sont donc calculés sur les mêmes couches et autour du même nid que le patch, mais pas à partir du patch lui-même. Ils sont calculés à 1 m pour 20 et 100 m, et sur des agrégats de 5 m pour 500 m. Le CNN et le GLM MIND ne voient donc pas la même étendue de paysage, ce qu'il faudra dire en comparant leurs performances.

## Modèle de déplacement : MULOT simplifié

Les règles et paramètres suivent le modèle individu-centré MULOT (Qonfluens, manuscrit en préparation), sous une forme simplifiée et vectorisée.

- **Nuits** du crépuscule à l'aube civils (soleil 6° sous l'horizon), calculés pour Niort (`twilight.py`, algorithme NOAA) : 8,5 h le 1er mai, 7,3 h le 31 mai. Pas de 10 min.
- **Distance visée** par nuit, log-normale de moyenne 340 m (femelles) et 1 000 m (mâles), CV 0,4. La vitesse est recalculée à chaque crépuscule : v = D / (T·3600·f_mobile), bornée entre 0,002 et 0,10 m/s.
- **Score** de chacun des 11 caps : persistance 1, habitat à 3 m devant (poids 2), femelles à 15 m (−1 pour les femelles, +0,5 pour les mâles), rappel au nid 45·((d−R)/R)², routes 0,5·ln r. Le rayon libre R = 0,85·√(A/π) vient du domaine vital visé A = 2 000 m² (F) et 11 000 m² (M). Tirage par softmax, β = 2.
- **Budget d'activité** à quatre états :
  - déplacement ;
  - pause alimentaire, déclenchée par un compteur de faim (Erlang de forme 4, moyenne 1/p, p = 0,13 F et 0,05 M), d'une durée moyenne de 80 min ;
  - retour au nid, avec une probabilité de 1/(6·30 h) par pas ;
  - halte au nid, de 31 min en moyenne.

  Pendant la dernière heure, les pauses s'arrêtent et toutes les souris rentrent au nid.
- **Favorabilité** des cultures selon leur hauteur : HS' = 0,3 + (HS − 0,3)·min(1, h/0,30 m). Les hauteurs par culture sur la période simulée sont une hypothèse de la configuration (blé 0,60→0,85 m, colza 1,0→1,3 m, maïs et tournesol 0,05→0,30 m). Les haies ont un plancher de 0,95, les prairies 8/9, les bois 9/9.
- **Nids** tirés dans le carré central avec une probabilité égale à HS, à 1,7 individu/ha, avec au moins 20 m entre deux nids de femelles. Une marge de 500 m entoure le carré central.

Vérification par rapport aux plages de la littérature (`tools/check_outputs.py`, configuration par défaut ; ± 25 % ou ± 1 erreur-type) :

| Indicateur | Prototype F / M | Littérature |
|---|---|---|
| Distance par nuit | 382 / 977 m | 300–500 / 820–1 370 m |
| Domaine vital (polygone convexe, 7 dernières nuits) | 0,36 / 1,11 ha | 0,25–0,75 / 1,22–2,11 ha |
| Pas de 10 min (deux sexes) | 14,5 m | 11,4–19 m |
| Intervalles de 10 min avec déplacement > 5 m, mâles | 0,74 | 0,774–0,827 |
| Retours au nid par nuit | 0,13 / 0,18 | « rares » |
| Part de la nuit en pause | 0,42 / 0,19 | — |

Deux indicateurs sortent de la plage de la littérature : le domaine vital des mâles (un peu petit) et la part d'intervalles en mouvement des mâles (0,74 contre au moins 0,774). L'explication la plus probable est une simplification que nous avons acceptée : il n'y a pas de changement de nid (environ 7 % par jour, jusqu'à 90 m dans MULOT), ce qui resserre les domaines vitaux. Le paysage est aussi synthétique.

**Simplifications acceptées** : pas de changement de nid, pas de refuge pour les mâles, pas de règle A (abandon du nid, sans objet en mai), pas de mortalité. Les femelles voisines sont comptées dans un carré de 25 m sur une grille de 5 m (625 m² contre un disque de 707 m²). Il n'y a pas d'exposition au nid.

## Ce que fait chaque module (`impregnation/`)

- `landscape.py` : tuiles à 1 m, stockées sous forme compacte (un code d'occupation sur un octet, puis tables de favorabilité et de résistance). On y trouve des parcelles de blé, maïs, colza et tournesol, en bio ou en conventionnel, des prairies, des bois, des haies de 2 à 4 m sur une partie des bords de parcelle, et des routes de 6 m. L'empreinte de dépôt vaut 1 dans les parcelles traitées, puis décroît exponentiellement avec la distance (12 m). Les champs aléatoires sont générés sur une grille grossière puis interpolés.
- `movement.py` : MULOT simplifié (voir ci-dessus).
- `twilight.py` : crépuscule et aube civils.
- `engine.py` : exposition, PBK et enregistrement horaire, en minutes entières. Ce moteur est commun à la simulation et au rejeu.
- `substances.py` : substances **synthétiques** (SUB01…), avec logKow, logKoa et DT50 tirés au hasard et un calendrier d'applications par culture.
- `pbk.py` : PBK linéaire aux **conventions de rPBK**, avec incorporation **à sens unique** dans le poil (demi-vie de renouvellement 30 j). Solution exacte par exponentielle de matrice.
- `features.py` : patchs à 1 m et buffers MIND.
- `mulot_io.py` : lecture et mise sur une grille commune des trajectoires GAMA.
- `backends.py` : détection de rPBK, spacemodR et MULOT.

## Brancher les vrais outils

**Vraies trajectoires MULOT (GAMA).** Les simulations lourdes tournent sur une autre machine. Avec `sauver_trajectoires <- true`, MULOT écrit un CSV (`nuit, date, id, sexe, x_l93, y_l93, hs, haie`) :

```bash
MULOT=/chemin/vers/MULOT
python3 tools/mulot_site_to_block.py $MULOT/04_gama/includes/v1_dev data/site_v1_dev
python3 generate.py --external-blocks data/site_v1_dev \
    --mulot-trajectories $MULOT/04_gama/results/v3_trajectoires_v1_dev.csv --out data/replay_v1_dev
```

`mulot_site_to_block.py` convertit un site GAMA (favorabilité EUNIS en classes 1 à 9, résistance, fraction de haie, cartes de traitement par culture, à 5 m en Lambert-93) au format de bloc.

Chaque enregistrement devient un pas de 10 min. L'exposition, le PBK, les patchs et les buffers sont ensuite calculés comme pour la simulation. Le nid est la première position de chaque souris, sauf si `--mulot-nests id,x_l93,y_l93` est fourni ; c'est préférable avec le modèle actuel, où les nids changent.

Testé sur les 30 mulots et 19 nuits de `v3_trajectoires_v1_dev.csv` : contrôle rPBK juste à 2e-14. Les haies lues dans le bloc concordent à 100 % avec la colonne `haie` de GAMA, et la favorabilité concorde à 100 % hors cultures une fois le plancher des haies appliqué : les coordonnées sont bien alignées.

Attention : la hauteur des cultures vient de la configuration (mai). Pour un rejeu à une autre date, adaptez `crop_height_m`.

**rPBK.** C'est automatique si le paquet est installé : `R/pbk_rpbk.R` recalcule 8 individus avec `rPBK::responsePBK` et `exposurePBK(compartment = "gut")`, et l'écart est d'environ 1e-13. Pour utiliser des taux calés sur données, passez les tirages d'un `fitPBK` à `responsePBK`.

**spacemodR / vrais paysages.**
```bash
Rscript R/export_spacemodR_layers.R --demo data/ext_demo        # exemple avec spacemodR::habitat_raster
python3 generate.py --external-blocks data/ext_demo [bloc2 ...] # chaque dossier = un bloc spatial
```
Les couches doivent avoir des cellules de 1 m, ou un multiple entier de 1 m (les cellules plus grosses sont répétées). Les couches sont `landclass`, `crop`, `organic`, `hedge`, `road`, et en option `hs`, `resistance` et `hedge_axis`. La ligne 1 est au nord : y croît vers le sud, à partir de `ymax`.

## Consommer les sorties

```python
import numpy as np, pandas as pd, torch
X = torch.from_numpy(np.load("data/patches.npy", mmap_mode="r")[:256].astype(np.float32))  # lot [256,6,128,128]
Z = torch.from_numpy(np.load("data/trajectories.npy"))    # [N,T,8], vue cible JEPA
meta = pd.read_csv("data/metadata.csv"); test = meta.block == 0
```
```r
d <- read.csv("data/metadata.csv")
# cmdstanr : y = log_conc_obs ; si is_censored, contribution normal_lcdf(log(lod) | mu, sigma)
```

Repère obtenu avec la configuration par défaut : une régression linéaire sur les buffers MIND et les propriétés des substances, validée bloc par bloc, explique R² ≈ 0,33 de `log_conc_true`. C'est moins qu'en v0.1 (0,50). Explication probable, non vérifiée : en mai les céréales hautes sont presque aussi favorables que les haies, les souris passent plus de temps dans les parcelles, et leurs trajets, que les buffers ne voient pas, comptent davantage.
