# learn/ — JEPA (PyTorch, CPU) → GLM bayésien censuré (Stan), comparé à MIND et à un CNN supervisé

Entrées : sorties de `generate.py` dans `data/` (`patches.npy [N,6,128,128]` float16, `trajectories.npy [N,T,8]`, `metadata.csv`).

```bash
cd proto_impregnation
.venv/bin/python learn/train_jepa.py          # Partie A : 3 graines, ~7,5 min CPU (4 threads)
Rscript learn/fit_stan_glm.R                  # Partie B : GLM censurés, ~2 min (+ compilation la 1re fois)
```

Environnement Python : `.venv` créé avec `uv venv` + `uv pip install torch --index-url https://download.pytorch.org/whl/cpu numpy scipy` (CPU seul, ~900 Mo).
Stan : `fit_stan_glm.R` utilise **cmdstanr** s'il est installé, sinon **rstan** (installé ici), avec le même `stan/glm_censored.stan`.
Pour installer cmdstanr : `install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos"))); cmdstanr::install_cmdstan(cores = 2)`. Comptez environ 1 Go de disque et 10 min de compilation.

## Découpage

Le découpage se fait strictement par `block` : train = blocs 0–5 (1 500 individus), validation = bloc 6, test = bloc 7 (`--test-blocks`, `--val-blocks`).
Toutes les normalisations (moyennes et écarts-types des canaux du patch, variables tabulaires, trajectoires) sont estimées sur le **train seul**.
Le GLM Stan est ajusté sur un sous-échantillon de 200 individus tirés dans les blocs de train (`n_train=`).

## Dimensions

| Objet | Forme |
|---|---|
| Vue contexte x : patch | `[B, 6, 128, 128]` (float16 sur disque, float32 par lot, standardisé) |
| x : tabulaire | `[B, 4]` : logKow, logKoa, log DT50, sexe. L'espèce est encodée en indicatrice ; elle est constante ici (une seule espèce), donc retirée, mais le code la garde pour le transfert. |
| `E_theta` CNN | Conv2d 6→16 (5×5, pas 2) → 16→32 (3×3, pas 2) → 32→32 (3×3, pas 2), BatchNorm + ReLU, AdaptiveAvgPool → `[B, 32]` |
| `E_theta` MLP tabulaire | `[B, 4]` → `[B, 16]` ; concaténation `[B, 48]` → MLP → **s_x `[B, 8]`** |
| `P_phi` | MLP 8 → 32 → 8 : **ŝ_y `[B, 8]`** |
| Vue cible y | trajectoire `[B, 8, 720]` (horaire, 30 j) ; c, dépôt en log1p ; standardisée |
| `E_y` / `E_ema` | Conv1d 8→32 (k = pas = 24 h) → `[B, 32, 30]` → Conv1d k3 → AdaptiveAvgPool1d(4) → `[B, 128]` → MLP → **s_y `[B, 8]`** |

## Objectif JEPA

```
L = 25 [ |ŝ_y − sg(s_y^ema)|² + |sg(ŝ_y) − s_y^online|² ] + 25 [ var(ŝ_y) + var(s_y^online) ] + 10 [ cov(ŝ_y) + cov(s_y^online) ]
```

Les poids se règlent avec `--var-weight` (25 par défaut) et `--cov-weight` (10 par défaut).
Avec un poids de covariance de 1, l'espace s'effondrait partiellement : rang effectif d'environ 2,5 sur 8 (voir `RESULTS.md`).
`--drop-target-channels c_central c_hair` retire les concentrations internes de la vue cible. Ces canaux sont privilégiés : la valeur finale de `c_hair` est le label.

Les deux vues sont de nature différente (raster contre série temporelle). L'encodeur cible ne peut donc pas être une copie EMA de l'encodeur de contexte comme dans I-JEPA. On utilise un encodeur cible « en ligne » `E_y`, attiré vers ce que le contexte sait prédire et empêché de s'effondrer par VICReg. Sa copie EMA (τ = 0,99, sans gradient) fournit les cibles du terme de prédiction.

Diagnostics anti-effondrement, à chaque époque sur la validation : variance minimale par dimension et **rang effectif** (exponentielle de l'entropie des valeurs singulières normalisées ; il vaut 8 si l'espace est utilisé de façon isotrope, 1 en cas d'effondrement sur une droite).

Après entraînement, `E_theta` et `P_phi` sont **gelés**. Le script exporte ŝ_y = P_phi(E_theta(x)), calculé à partir de x seul et donc disponible au test, dans `outputs/jepa_embeddings.csv` (une ligne par individu et par graine). `jepa_targets_privileged.csv` contient s_y, calculé à partir des trajectoires : c'est de l'information privilégiée, à ne jamais utiliser au test.

## Baseline supervisée

Elle a **la même architecture** (`E_theta` + tête linéaire) et est entraînée directement sur `log_conc_obs` avec une vraisemblance **Tobit**, c'est-à-dire censurée à gauche sous log(lod). La meilleure époque est retenue sur le bloc de validation. Un contrôle sur `log_conc_true`, par MSE, est entraîné sur une graine.

## GLM censuré (Stan)

y_i ~ N(α + X_i β, σ) si l'échantillon est observé ; si `is_censored`, la contribution est `normal_lcdf(log(lod_i) | μ_i, σ)`.
Convention vérifiée par le script : `lod` est à l'échelle naturelle, et `log_conc_obs` vaut `log(lod)` quand l'échantillon est censuré.

Quatre jeux de covariables :
- chimie + sexe seuls (référence) ;
- **MIND** : 12 buffers + chimie ;
- **JEPA-Stan** : les 8 dimensions ŝ_y + chimie, avec un ajustement par graine JEPA.

Le CNN supervisé est noté avec les mêmes métriques.

Métriques sur le bloc test :
- RMSE et corrélation de Spearman de la moyenne a posteriori de μ par rapport à `log_conc_true` ;
- couverture de l'intervalle prédictif à 90 %, en tenant compte de la censure : un échantillon censuré est couvert si l'intervalle descend sous log(lod) ;
- log-densité prédictive moyenne, censure incluse.

Diagnostics MCMC : R̂ maximal, ESS bulk et tail minimaux, divergences.

**Limite à garder en tête** : le patch couvre 128 m, alors que les buffers MIND vont jusqu'à 500 m. Le JEPA ne voit pas le contexte paysager lointain ; MIND ne voit pas la structure fine (haies de 2–4 m, bords de parcelle) autour du nid.

Résultats et interprétation : `RESULTS.md`.
