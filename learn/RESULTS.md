# Résultats — JEPA → GLM censuré (Stan), comparé à MIND et au CNN supervisé

Données synthétiques v0.2 (2 000 individus, 8 blocs spatiaux). Découpage par bloc : train = blocs 0–5 (1 500), validation = bloc 6, **test = bloc 7 (250 individus, 15 % censurés)**.
Le GLM Stan est ajusté sur **200 individus** tirés dans les blocs de train (24 % censurés). Backend : rstan 2.32.7, avec le même `glm_censored.stan` que pour cmdstanr.
Convention vérifiée : `lod` est à l'échelle naturelle (0,49–725) ; sur les lignes censurées, `log_conc_obs = log(lod)` (écart max 7,7e-09).

Commandes :

```bash
.venv/bin/python learn/train_jepa.py                    # 446 s (3 graines, 4 threads)
Rscript learn/fit_stan_glm.R                            # 1,6 min, compilation comprise
# ablation : vue cible sans les concentrations internes
.venv/bin/python learn/train_jepa.py --out learn/outputs_ablation --skip-supervised --no-control \
    --drop-target-channels c_central c_hair             # 215 s
Rscript learn/fit_stan_glm.R out=learn/outputs_ablation
```

## 1. Diagnostics MCMC

Ils sont bons pour tous les ajustements, dans les deux séries : R̂ max ≤ 1,01, ESS bulk min ≥ 880, ESS tail min ≥ 980, **0 divergence**, 4 à 6 s par ajustement (4 chaînes × 500 itérations après chauffe).

## 2. Série principale (vue cible complète, `--cov-weight 10`)

Les métriques sont calculées sur le bloc test par rapport à `log_conc_true`, sauf mention contraire.

| Modèle | RMSE | Spearman | couv. 90 % (obs., censure) | couv. 90 % (vraie) | lpd moyenne |
|---|---|---|---|---|---|
| Stan : chimie + sexe seuls | 3,16 | 0,439 | 1,000 | 1,000 | −2,39 |
| Stan : MIND (12 buffers) + chimie | 2,36 | 0,698 | 0,964 | 0,936 | −2,14 |
| Stan : JEPA ŝ (graine 0) + chimie | 2,20 | 0,786 | 0,960 | 0,956 | −2,06 |
| Stan : JEPA ŝ (graine 1) + chimie | 2,32 | 0,725 | 0,952 | 0,932 | −2,10 |
| Stan : JEPA ŝ (graine 2) + chimie | 2,28 | 0,790 | 0,956 | 0,944 | −2,07 |
| CNN supervisé Tobit (graine 0), 1 500 individus | 1,90 | 0,755 | 0,964 | 0,944 | −1,90 |
| CNN supervisé Tobit (graine 1) | 2,13 | 0,776 | 0,972 | 0,944 | −2,05 |
| CNN supervisé Tobit (graine 2) | 1,80 | 0,814 | 0,964 | 0,956 | −1,90 |
| Contrôle : CNN sur `log_conc_true` (MSE) | 1,89 | 0,790 | — | — | — |

Sur la moyenne des graines, JEPA-Stan obtient un RMSE de 2,27, un Spearman de 0,767 et une lpd de −2,08. Il fait mieux que MIND pour **chacune** des trois graines.

Diagnostics JEPA sur le test :
- rang effectif de ŝ : 4,39, 4,92 et 4,63 sur 8 ;
- sonde linéaire ŝ + chimie : Spearman 0,763, 0,695 et 0,771 ;
- sonde sur s_y, l'encodage privilégié de la trajectoire : environ 0,93–0,95.

Les intervalles prédictifs sont **conservateurs** : la couverture va de 0,95 à 1,0 pour un niveau nominal de 0,90.

## 3. Ablation : vue cible sans `c_central` ni `c_hair`

| Modèle | RMSE | Spearman | couv. 90 % (obs.) | couv. 90 % (vraie) | lpd moyenne |
|---|---|---|---|---|---|
| Stan : JEPA ŝ (graine 0) + chimie | 2,27 | 0,747 | 0,912 | 0,912 | −2,04 |
| Stan : JEPA ŝ (graine 1) + chimie | 3,08 | 0,495 | 1,000 | 1,000 | −2,38 |
| Stan : JEPA ŝ (graine 2) + chimie | 2,38 | 0,726 | 0,956 | 0,940 | −2,12 |

Les références sont inchangées : chimie seule 3,16 / 0,439 ; MIND 2,36 / 0,698.
Dans l'ablation :
- rang effectif : 4,36, 3,43 et 4,35 ;
- sondes (Spearman) : 0,738, 0,429 et 0,702.

## 4. Interprétation

1. **La chaîne fonctionne de bout en bout.** Les ŝ de l'encodeur gelé sont calculés à partir du contexte seul (patch et chimie), donc disponibles au test. Ils entrent dans un GLM bayésien censuré qui converge proprement, et la censure est traitée de façon cohérente dans la vraisemblance, la couverture et la lpd.
2. **Une bonne part du gain JEPA vient de canaux privilégiés.** Dans la série principale, la vue cible contient `c_hair(t)`, dont la valeur finale *est* le label non censuré. Le pré-entraînement « auto-supervisé » a donc vu indirectement les labels des 1 500 individus de train. Sans ces canaux, JEPA-Stan revient en moyenne au niveau de MIND (Spearman moyen ≈ 0,66 contre 0,70) et devient instable selon la graine : la graine 1 retombe presque au niveau du modèle chimie seule.
   **Conclusion honnête : dans ce prototype, rien ne montre que JEPA apprenne de l'exposition à partir du seul mouvement mieux que les buffers MIND.**
3. **Le CNN supervisé reste devant**, mais il a utilisé 1 500 individus étiquetés, contre 200 pour Stan. La comparaison équitable, à budget d'étiquettes égal, reste à faire (CNN Tobit sur les 200 mêmes individus).
4. **Effondrement partiel.** Avec un poids de covariance de 1, le rang effectif était de 2,4–2,7 sur 8. On a retenu 10 par une règle sans label : le plus grand rang en validation tel que la variance minimale reste ≥ 0,3. **Transparence** : la sonde du test a aussi été regardée pendant ce réglage (sur la graine 0, poids 1, 10 et 25). Le chiffre JEPA de la série principale est donc légèrement optimiste.
5. **Incertitude statistique.** Il n'y a qu'un bloc test de 250 individus et trois graines. Les écarts de 0,05 en Spearman entre MIND et JEPA sont du même ordre que la variabilité entre graines. Il faut une validation croisée bloc par bloc (8 plis) avant de conclure.

## 5. Limite d'étendue : patch de 128 m contre buffers de 500 m

Le patch (128 × 128 px à 1 m) couvre ±64 m autour du nid. Les buffers MIND vont jusqu'à **500 m**. Les deux représentations ne voient donc pas le même paysage :
- JEPA ne voit pas le contexte lointain (parcelles traitées à 100–500 m, rapport bio/conventionnel du voisinage) ;
- MIND ne voit pas la structure fine (haies de 2–4 m, lisières, position exacte du nid par rapport aux bords de parcelle).

Un écart de performance mêle donc l'effet de la *méthode* et celui de l'*étendue spatiale*. Les pistes pour séparer les deux :
- ajouter au patch un second canal multi-échelle, par exemple 512 m à 4 m/px ;
- ou restreindre MIND aux buffers de 20 et 100 m pour comparer à étendue égale.

## 6. Prochaines étapes suggérées

- Validation croisée bloc par bloc (leave-one-block-out) pour MIND, JEPA (avec et sans canaux privilégiés) et le CNN.
- Vue cible « honnête » par défaut : déplacement, habitat et dépôt externe seulement. Les concentrations internes servent en contrôle positif.
- CNN supervisé à budget d'étiquettes égal (200 individus).
- Patch multi-échelle (§ 5).
- Passage à cmdstanr/CmdStan quand l'espace disque le permet (aucun changement de code).
