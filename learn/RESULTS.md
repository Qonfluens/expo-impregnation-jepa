# Results — critique and cross-validated evaluation of the prototype

Synthetic data v0.2: 2,000 individuals in 8 spatial blocks, 30 nights from 1 May, 6 synthetic substances, 25 % censored. All results below are on held-out spatial blocks, against the true (uncensored) log hair concentration.

This file replaces the first single-split report (test block 7, 3 seeds), whose outputs are kept in `outputs_single_privileged/` (full target view) and `outputs_single_honest/` (target view without internal concentrations). Section 6 explains which of its conclusions survive.

```bash
.venv/bin/python generate.py --no-r        # adds patches_coarse.npy; other outputs unchanged byte for byte
.venv/bin/python learn/run_cv.py           # 8 folds, 78 min (4 threads)
Rscript learn/fit_stan_cv.R                # 248 Stan fits, 26 min
.venv/bin/python tools/run_design.py       # 26 scenarios, 12 min
```

## Benchmark (latest, 2026-12-04)

How the models work: [MODELS.md](MODELS.md). Values: `outputs_benchmark.csv` (`tools/make_benchmark.py`). The JEPA here never sees the true deposit: its target view reads the deposit from the analyst's map (section 11). Sections 2–10 used the true deposit in the JEPA target view, which acts as an exposure oracle; their JEPA numbers are optimistic and are superseded by sections 11–12.

![Benchmark, 200 labels](figures/benchmark_N200.svg)

![Benchmark, 50 labels](figures/benchmark_N50.svg)

## 1. What changed in the protocol

| Problem in the first report | Change |
|---|---|
| The JEPA target view contained `c_hair(t)`, whose final value is the label: the "self-supervised" pre-training saw the labels of all 1,500 training individuals. | The target view leaves out `c_central` and `c_hair` by default ("honest" view: movement, habitat, hedge, activity, external deposit). `--privileged-targets` restores them, as a positive control only. |
| One test block, three seeds: differences of 0.05 were within seed noise. | Leave-one-block-out CV: 8 folds of 250 test individuals; JEPA pre-trained on the 6 training blocks of each fold. |
| The CNN used 1,500 labels and early-stopped on the labelled validation block; Stan used 200 labels. | Equal label budget. In each fold, one permutation of the training pool defines nested subsets N = 50, 100, 200, 400, 800, 1,500. Stan and the CNN use the same N individuals; the CNN early-stops on 20 % of them and never sees other labels. |
| The 128 m patch and the 500 m buffers do not cover the same extent. | Two comparisons at equal extent: MIND 20/100 m against the 128 m patch, and a multi-scale JEPA (128 m at 1 m + 512 m at 8 m) against MIND 20/100/500 m. |
| The pooled Spearman mixes differences between substances (which chemistry captures) with differences between individuals. | Added a **within-substance Spearman** (computed within each substance, weighted mean): the share of the ranking that comes from the landscape. Also added the width of the 90 % predictive interval. |
| No reference for what is achievable. | Two **oracles** using simulated quantities that are never observable in the field: the true mean external exposure, then the true TK rates. They are ceilings, not models. |

MCMC diagnostics over the 248 fits: max R̂ 1.013, min bulk ESS 570, min tail ESS 730, no divergence.

## 2. Main results at N = 200 labels (mean ± SD over 8 folds)

> **Superseded for the JEPA** (section 11): the target view of this section contains the true deposit along the track, whose mean is the exposure oracle (rank correlation 1.00). MIND and CNN numbers are unaffected.

| Model (+ chemistry and sex) | RMSE | Spearman | Within-substance Spearman | 90 % coverage | 90 % width | mean lpd |
|---|---|---|---|---|---|---|
| Chemistry + sex | 3.24 | 0.28 | 0.02 ± 0.08 | 0.98 | 12.0 | −2.29 |
| Substance identity + sex | 3.12 | 0.38 | 0.02 ± 0.08 | 0.95 | 11.0 | −2.24 |
| MIND 20/100 m | 2.84 | 0.55 | 0.48 ± 0.08 | 0.93 | 10.4 | −2.15 |
| MIND 20/100/500 m | 2.94 | 0.55 | 0.49 ± 0.07 | 0.93 | 10.7 | −2.16 |
| JEPA ŝ, honest, seed 0 | 2.59 | 0.67 | 0.51 ± 0.11 | 0.91 | 8.8 | −2.07 |
| JEPA ŝ, honest, seed 1 | 3.18 | 0.31 | 0.10 ± 0.15 | 0.97 | 11.9 | −2.27 |
| JEPA ŝ, multi-scale, seed 0 | 2.71 | 0.62 | 0.47 ± 0.12 | 0.86 | 7.9 | −2.15 |
| MIND + JEPA ŝ (seed 0) | 2.68 | 0.66 | 0.50 ± 0.09 | 0.91 | 9.2 | −2.08 |
| Supervised CNN, Tobit, same 200 labels | 3.17 | 0.46 | 0.43 ± 0.11 | 0.88 | 9.9 | −2.26 |
| *Control:* JEPA ŝ, leaky target view, seed 0 | 2.63 | 0.64 | 0.49 ± 0.11 | 0.92 | 9.0 | −2.10 |
| *Ceiling:* true mean external exposure | 0.35 | 0.98 | 0.92 ± 0.03 | 0.95 | 1.4 | −0.51 |
| *Ceiling:* true exposure + true TK rates | 0.15 | 1.00 | 1.00 ± 0.00 | 0.99 | 1.0 | −0.20 |

Paired differences of the within-substance Spearman over the 8 folds (mean ± standard error, folds won):
- JEPA seed 0 − MIND: +0.02 ± 0.03 (5/8);
- MIND + JEPA − MIND: +0.01 ± 0.02 (5/8);
- multi-scale JEPA − JEPA (seed 0): −0.03 ± 0.02 (3/8);
- MIND 500 m − MIND 20/100 m: +0.01 ± 0.01 (5/8);
- CNN − MIND: −0.06 ± 0.02 (1/8).

## 3. Label-budget curves

| N | MIND within / RMSE | JEPA seed 0 within / RMSE | JEPA seed 1 within / RMSE | CNN within / RMSE |
|---|---|---|---|---|
| 50 | 0.38 / 3.62 | 0.47 / 2.95 | 0.08 / 3.66 | 0.35 / 3.13 |
| 200 | 0.49 / 2.94 | 0.51 / 2.59 | 0.10 / 3.18 | 0.43 / 3.17 |
| 1,500 | 0.50 / 2.75 | 0.50 / 2.53 | 0.19 / 3.09 | 0.65 / 2.15 |

The full curves (50 to 1,500) are in `outputs_cv/cv_summary.csv` and on the logbook site. The GLM heads (MIND, JEPA) saturate from N ≈ 200: more labels narrow their intervals slightly but do not improve the ranking. The CNN keeps improving and overtakes everything from N ≈ 800. The CNN's intervals are too narrow at small N (coverage 0.85–0.89 for a nominal 0.90), whereas the Stan GLMs stay at or above nominal.

## 4. Simulation design (one factor at a time, N = 200, block CV, 2 replicate seeds)

Within-substance Spearman, mean over 8 folds × 2 landscape replicates (`outputs_design/design_summary.csv`). The fit is the posterior mode of the same censored model as Stan.

| Factor (default) | Level | MIND | Oracle exposure | Oracle exposure + TK |
|---|---|---|---|---|
| — | default | 0.53 | 0.91 | 1.00 |
| TK inter-individual variability (0.25) | 0.10 / 0.50 | 0.54 / 0.52 | **0.94 / 0.86** | 1.00 / 1.00 |
| Central elimination rate, 1/h (0.08) | 0.02 / 0.32 | 0.53 / 0.53 | 0.91 / 0.91 | 0.99 / 1.00 |
| Hair turnover half-life, days (30) | 15 / 60 | 0.54 / 0.53 | 0.91 / 0.91 | 1.00 / 1.00 |
| Analytical noise, SD log (0.25) | 0.10 / 0.50 | 0.53 / 0.53 | 0.91 / 0.91 | 1.00 / 0.99 |
| Censored share (0.25) | 0.10 / 0.50 | 0.53 / 0.54 | 0.91 / 0.91 | 1.00 / 1.00 |
| Bias of the observed deposit map, SD log (0.30) | 0.0 / 1.0 | **0.59 / 0.42** | 0.91 / 0.91 | 1.00 / 1.00 |

Only two factors matter: the quality of the observed deposit map for MIND, and TK variability for the exposure oracle. Analytical noise, censoring (10–50 %), elimination rate and hair turnover leave the rankings unchanged. The landscape replicate matters more than any TK or measurement factor: at default, MIND scores 0.46 with one replicate seed and 0.61 with the other.

The reason is the dynamic range. Within a substance, the true log concentration has an SD of about 3 (ln scale); the 5–95 % range spans 3.2 to 3.8 orders of magnitude. Almost all of it comes from external exposure (SD of log exposure within a substance ≈ 2.9). Analytical noise with an SD of 0.5 is small next to it, and so is a 50 % censored share.

## 5. What works, what does not

> **Superseded for the JEPA** (section 11): the target view of this section contains the true deposit along the track, whose mean is the exposure oracle (rank correlation 1.00). MIND and CNN numbers are unaffected.

**Works**
- The full chain runs end to end under block CV: frozen JEPA embeddings, censored Bayesian GLM, consistent censoring in likelihood, coverage and lpd, clean MCMC diagnostics on every fit.
- The Stan GLMs are well calibrated: 90 % coverage of 0.91–0.98 at every budget (above nominal for the weakest models).
- **With a good seed, JEPA is label-efficient.** At N = 50, JEPA seed 0 ranks individuals better than MIND (within-substance 0.47 against 0.38) with lower RMSE (2.95 against 3.62) and narrower intervals (9.5 against 13.2).
- At equal ranking from N = 200, JEPA seed 0 gives lower RMSE, narrower intervals and a better lpd than MIND. Its pooled Spearman is higher (0.67 against 0.55), but its within-substance Spearman is not. The gain therefore comes from the level of each substance and individual, not from the ranking within a substance. A plausible source, not verified, is that the encoder mixes chemistry and landscape non-linearly. MIND enters the GLM additively.

**Does not work, or brings no gain**
- **JEPA does not rank individuals better than MIND** (+0.02 ± 0.03 at N = 200, +0.00 at N = 1,500), and adding JEPA to MIND brings nothing (+0.01 ± 0.02).
- **JEPA is unstable across seeds.** Seed 1 fails in every fold (within-substance 0.10 at N = 200). Its embedding is less used: effective rank on the validation block 2.4–3.7 against 2.9–5.0 for seed 0. A label-free rule, keeping the seed with the highest validation effective rank, would have picked seed 0 in all 8 folds. That rule was found *after* seeing the results and rests on two seeds: it has to be fixed in advance and tested on more seeds.
- **The multi-scale patch does not help** (−0.03 ± 0.02), and MIND gains nothing from its 500 m buffers (+0.01 ± 0.01). In this simulator exposure is local: home ranges ≤ 1 ha, drift footprint decaying over 12 m. The extent mismatch flagged in the first report is not what limits the models.
- **The supervised CNN is worse than MIND at equal budget up to N = 400** (−0.06 ± 0.02 at N = 200) and under-covers at small N. It only overtakes from N ≈ 800 (0.65 at N = 1,500). Its lead in the first report came from its label budget.
- **The headroom is large and untouched.** The true exposure reaches 0.92; the best landscape representation, 0.51. No representation recovers half of the recoverable within-substance ranking.

## 6. What remains of the first report

- The leak was real: the target view contained the label channel. It is now removed by default.
- But **the conclusion "the JEPA gain comes from the privileged channels" does not hold under CV.** With the same seed, the leaky view does no better than the honest view (0.49 against 0.51 within-substance at N = 200). In the single split, the honest seeds gave 0.75, 0.50 and 0.73 (pooled Spearman), against 0.79, 0.73 and 0.79 for the leaky view. That difference was mostly seed variability, which the single split could not separate.
- "The supervised CNN stays ahead": only with 1,500 labels.
- "Predictive intervals are conservative": still true for the weak models (chemistry only: 0.98–1.00), no longer for MIND and JEPA (0.91–0.93).

## 7. Critique of the prototype, in view of calibration

**Simulator**
1. **Implausible dynamic range.** Within a substance, hair concentrations span 3.5 orders of magnitude, driven by the external exposure. This makes analytical noise and censoring negligible and lets a perfect exposure covariate explain 92 % of the ranking. The spread of external exposure (drift footprint, contact rate, deposit amounts) is the first quantity to calibrate on field data. Until then, the design's conclusions on noise and censoring are not transferable.
2. **The landscape representations miss the substance-specific treatment.** The observed deposit layer `ppp_obs` aggregates every substance (a treatment-intensity map), whereas exposure to a substance depends on the crops treated *with that substance* and on the application dates. Neither the patch nor the buffers carry this. This is the most likely reason for the gap between 0.5 and 0.92 (hypothesis, to be tested with substance-specific deposit channels built from the crop × substance calendar).
3. **The observed deposit map is generated from the true footprint** (multiplicative bias + noise). Its quality is a free parameter that moves MIND from 0.42 to 0.59. Field inputs (crop maps, treatment-frequency indicators) will be coarser; this parameter must be set from what a real map can deliver.
4. **TK is weakly identifiable from hair alone.** With a 30-night window and a per-substance LOD quantile, the elimination rate and hair turnover leave the rankings unchanged; only the inter-individual variability matters. Calibrating ke, khair and turnover will need kinetic data (blood or serial hair, through rPBK), not endpoint hair concentrations.
5. **Censoring is defined relative to the data** (LOD = 25 % quantile per substance, then sample-level variability). Every substance is therefore censored at the same rate by construction. A fixed analytical LOD, with censoring rates that vary between substances (possibly close to 100 %), is more realistic and more demanding.
6. **Six substances only.** The three chemistry covariates act as a six-level factor, and every test block contains the same substances. Nothing here tells whether the model generalises to a new substance; that needs a leave-one-substance-out evaluation with more substances.
7. **Landscape realisations dominate the variability** (fold-to-fold SD of 0.07–0.11 for MIND, 0.46 against 0.61 between two replicate landscapes). Eight blocks give wide standard errors; conclusions on differences below 0.05 need more blocks.
8. **Movement** is a simplified MULOT (Qonfluens, manuscript in preparation) without nest changes, refuges or mortality; two indicators are slightly outside the literature ranges (males). The replay of real MULOT/GAMA tracks exists (`--mulot-trajectories`) but has not yet been evaluated with the learning chain.

**Learning**
1. Seed instability makes any single JEPA run unreliable: several seeds and an a-priori label-free selection rule (or an ensemble) are needed.
2. The JEPA head is linear in 8 dimensions. Its gain in level (RMSE, lpd) without a gain in ranking deserves a dedicated check: GLM with chemistry interactions, a non-linear head, or a JEPA without the tabular branch.
3. The VICReg weights (variance 25, covariance 10) were tuned on the single split while looking at the test probe; they were not re-tuned here, but they were not chosen blind either.
4. The CNN baseline is small and trained with a fixed step budget; a stronger baseline (augmentation, pretrained weights) could move its curve to the left.

## 8. Substance-specific deposit channel (follow-up of section 7, simulator point 2)

> **Superseded for the JEPA** (section 11): the target view of this section contains the true deposit along the track, whose mean is the exposure oracle (rank correlation 1.00). MIND and CNN numbers are unaffected.

`generate.py --set patch.substance_channel=true` adds a 7th patch channel `ppp_sub_obs` (fine and coarse patches) and buffers `ppp_sub_mean_{20,100,500}`. The map is the deposit of the individual's own substance: drift footprint × mean load of that substance on the nearest treated crop over the 30 nights (crop × substance × application dates, true dissipation) + regional background, then the **same** local bias field and noise level as `ppp_obs`. Landscape, tracks and hair values are unchanged byte for byte, so the comparison with sections 2–3 is paired. Run on Scaleway Serverless Jobs (one job per fold, `scaleway/`), Stan locally: 296 fits, max Rhat 1.014, no divergence.

Within-substance Spearman, mean over 8 folds (`outputs_cv_subch-2026-12-04/cv_summary.csv`):

| model | N = 50 | N = 200 | N = 1,500 |
|---|---|---|---|
| MIND (12 buffers, unchanged) | 0.38 | 0.49 | 0.50 |
| MIND + substance buffers | 0.64 | 0.76 | 0.80 |
| JEPA honest, seed 0 (7 channels) | **0.79** | 0.80 | 0.80 |
| JEPA honest, seed 1 (7 channels) | 0.78 | 0.78 | 0.79 |
| supervised CNN (7 channels) | 0.70 | **0.82** | **0.88** |
| oracle: true external exposure | | 0.92 | |

- The hypothesis holds: **most of the gap to the oracle came from the missing substance-specific information** (0.50 → 0.80–0.88 against 0.92).
- JEPA is the most label-efficient representation: at N = 50 it beats MIND + substance buffers in 7 folds of 8 (+0.15), and it reaches its plateau with 50 labels. At N = 1,500 it ties with MIND + substance buffers (4/8) and the CNN is better (0.88, 8/8 against MIND + substance buffers).
- The seed collapse of section 5 disappears with this channel (seed 1: 0.78 against 0.10). Collapse looks tied to a weak context signal rather than to the training procedure itself.
- Multi-scale and privileged variants still bring nothing (0.80 at N = 200).
- **Caveat, important:** the substance map is built with the simulator's own deposit model (true dissipation, true drift footprint), degraded only by the bias and noise of `ppp_obs`. It is the best case. Real application calendars are partial (declared at farm or regional level, dates uncertain, doses unknown); the size of the gain under realistic degradation is the next question. The JEPA comparison carries a second caveat, general to this prototype: its target view uses the deposit along tracks computed from the *true* deposit field, which a real simulator would not have (section 10, next step 5).

## 9. JEPA seeds, a selection rule fixed in advance, ensembles and a non-linear head

> **Superseded for the JEPA** (section 11): the target view of this section contains the true deposit along the track, whose mean is the exposure oracle (rank correlation 1.00). MIND and CNN numbers are unaffected.

Six seeds of the honest JEPA per fold (6-channel data of sections 2–3, `outputs_cv_seeds/`, `learn/eval_seeds.py`). Heads: Tobit MAP with the priors of the Stan GLM (linear), and a Tobit MLP (16 hidden units, early stopping inside the N labels, 5 restarts); MIND gets the same heads. The rule "keep the seed with the largest effective rank of s_hat on the validation block" was fixed before this run.

Within-substance Spearman, mean over 8 folds (`outputs_cv_seeds/seeds_summary.csv`):

| representation | head | N = 50 | N = 200 | N = 1,500 |
|---|---|---|---|---|
| MIND | linear | 0.38 | 0.49 | 0.50 |
| JEPA, selected seed | linear | **0.49** | **0.53** | 0.53 |
| JEPA, ensemble of 6 seeds (mean prediction) | linear | 0.46 | 0.52 | 0.53 |
| JEPA, 6 seeds concatenated | linear | 0.42 | 0.50 | 0.56 |
| single seeds (range) | linear | 0.07–0.49 | 0.10–0.53 | 0.19–0.53 |
| MIND | MLP | 0.43 | 0.46 | 0.48 |
| JEPA, selected seed | MLP | 0.45 | 0.49 | 0.59 |
| JEPA, 6 seeds concatenated | MLP | 0.45 | 0.53 | **0.60** |

- Seeds 0 and 1 reproduce the earlier run (0.51 and 0.10 at N = 200): training is deterministic.
- **The rule works prospectively**: it picks seed 3 in 7 folds and seed 5 in one; seed 3 is the best or tied-best seed. The selected seed beats MIND in 7/8 folds at N = 50 (+0.11) and at N = 200 (+0.04).
- The ensemble is as good as the selected seed at N ≥ 200 and needs no rule; it is the safer default.
- A non-linear head pays only with many labels: with 1,500 labels, JEPA + MLP reaches 0.59–0.60 against 0.48 for MIND + MLP (7/8 folds). Below 200 labels the linear head is better. The JEPA embedding therefore holds ranking information that a linear head does not use; MIND buffers do not gain from the same head.

**On the 7-channel data** (exact substance map, `outputs_cv_seeds_sub7/`): seeds no longer collapse (single seeds 0.77–0.81 at N = 200, linear head) and the effective ranks are close (3.8–5.4), so the selection rule matters less: it picks seeds 4, 0 and 2 and gives 0.79, slightly below the ensemble. Within-substance Spearman:

| representation | head | N = 50 | N = 200 | N = 1,500 |
|---|---|---|---|---|
| JEPA, selected seed | linear | 0.78 | 0.79 | 0.79 |
| JEPA, ensemble of 6 seeds | linear | **0.80** | 0.81 | 0.82 |
| JEPA, 6 seeds concatenated | linear | 0.72 | 0.83 | 0.85 |
| JEPA, ensemble of 6 seeds | MLP | 0.79 | 0.82 | 0.87 |
| JEPA, 6 seeds concatenated | MLP | 0.79 | **0.83** | **0.88** |
| supervised CNN (section 8) | — | 0.70 | 0.82 | 0.88 |
| MIND + substance buffers (section 8, Stan) | linear | 0.64 | 0.76 | 0.80 |

- The ensemble with a linear head is the best choice at small budgets (0.80 with 50 labels); with many labels, a non-linear head on the concatenated seeds **closes the gap with the CNN** at N = 1,500 (0.877 against 0.881, 4 folds of 8 each way).
- The JEPA therefore matches the CNN at every budget and is clearly ahead below 200 labels, subject to the target-view caveat of section 10.

## 10. Degraded substance maps (what an analyst could know)

Six scenarios of `patch.substance_map`, one full block CV each on Scaleway (JEPA honest seeds 0 and 1, CNN, Stan GLMs; 1,680 Stan fits, max Rhat 1.016, no divergence). Landscape, tracks and hair values are identical in every scenario; only the substance channel and buffers change. Summary: `outputs_degradation_summary.csv`; per scenario `outputs_cv_deg-<scenario>-2026-12-04/`.

Within-substance Spearman, mean over 8 folds:

| scenario | MIND + sub, N = 200 | JEPA s0, N = 50 | JEPA s0, N = 200 | CNN, N = 200 | CNN, N = 1,500 |
|---|---|---|---|---|---|
| no substance channel (section 2) | 0.49 (MIND) | 0.47 | 0.51 | 0.43 | 0.65 |
| exact calendar (section 8) | 0.76 | 0.79 | 0.80 | 0.82 | 0.88 |
| dates unknown (uniform over the season) | 0.80 | 0.82 | 0.84 | 0.84 | 0.88 |
| date error, SD 10 days | 0.76 | 0.76 | 0.78 | 0.77 | 0.85 |
| dose error, log SD 1 | 0.73 | 0.75 | 0.77 | 0.75 | 0.85 |
| 30 % of treated area missing | 0.62 | 0.55 | 0.60 | 0.59 | 0.74 |
| regional use only (crop unknown) | 0.48 | 0.63 | 0.69 | 0.71 | 0.86 |
| combined: dates unknown, dose SD 0.5, 20 % missing | 0.67 | 0.66 | 0.67 | 0.68 | 0.78 |

- **Application dates do not matter** at this scale: assuming uniform dates over the season is as good as the exact calendar (slightly better, within noise). Date errors of 10 days and dose errors of a factor 2.7 cost 0.03–0.05.
- **Missing treated area is the most damaging degradation** (−0.14 to −0.20 for every model). The realistic combination keeps about half of the gain (0.67–0.71 at N = 200 against 0.49 without the channel).
- **Regional use only** removes the information for the buffers (MIND + sub falls back to MIND), but not for the CNN with many labels (0.86 at N = 1,500). With 4 crops and 6 substances, a flexible model can learn the crop × substance pairing from the habitat channel (crop height), the chemistry covariates and the labels. This will not transfer to many crops and substances without labels for each pair.
- **Caveat on the JEPA under degradation.** The JEPA target view contains `ext_deposit`, the deposit along the simulated track, which the simulator computes from the *true* deposit. In real use the tracks would come from a simulator fed with the analyst's map. The JEPA results of this section are therefore optimistic, most visibly under "regional use only" (0.69 for the JEPA against 0.48 for the buffers). Item 5 of the next steps fixes this.

## 11. JEPA target view from the analyst's map

The target trajectories now carry a 9th channel, `ext_deposit_obs`: the analyst's map read along the same simulated track (the substance map when there is one, else `ppp_obs`). `run_cv.py --target-deposit analyst` puts it in the target view instead of the true deposit; this is what a movement simulator fed with real inputs would produce. Check on small data: the mean of the true deposit along the track has a rank correlation of **1.00** with the true mean exposure, i.e. the earlier "honest" target view contained the exposure oracle. The 8 scenarios of sections 8 and 10 were rerun with this view and 6 JEPA seeds (Scaleway, 64 jobs). JEPA = ensemble of the 6 seeds, linear Tobit head. Within-substance Spearman:

| scenario | MIND (+ sub), N = 50 | JEPA, N = 50 | CNN, N = 50 | MIND (+ sub), N = 200 | JEPA, N = 200 | CNN, N = 200 | CNN, N = 1,500 |
|---|---|---|---|---|---|---|---|
| no substance map | 0.38 | 0.39 | 0.35 | 0.49 | 0.47 | 0.43 | 0.65 |
| exact calendar | 0.64 | **0.83** | 0.70 | 0.76 | **0.84** | 0.82 | 0.88 |
| dates unknown | 0.69 | **0.81** | 0.75 | 0.80 | 0.83 | 0.84 | 0.88 |
| date error 10 d | 0.64 | **0.77** | 0.69 | 0.76 | 0.80 | 0.77 | 0.85 |
| dose error | 0.59 | **0.76** | 0.61 | 0.73 | 0.79 | 0.75 | 0.85 |
| 30 % parcels missing | 0.51 | 0.54 | 0.51 | 0.62 | 0.60 | 0.59 | 0.74 |
| regional use only | 0.37 | 0.35 | **0.54** | 0.48 | 0.41 | **0.71** | 0.86 |
| combined degradations | 0.53 | **0.70** | 0.64 | 0.67 | **0.73** | 0.68 | 0.78 |

- **Without a substance map the JEPA brings nothing** (0.47 against 0.49 for MIND at N = 200). Its earlier lead (sections 2, 5, 9) came from the oracle in its target view. Seed collapse also disappears with the honest view.
- **With a substance map the JEPA stays the most label-efficient model**: at N = 50 it leads MIND + substance buffers by 0.12–0.19 and the CNN by 0.06–0.15 in every scenario where the map carries the crop × substance information. With 1,500 labels the CNN is better.
- **Regional use only**: the JEPA cannot learn the crop × substance pairing any more (its target no longer contains it); the CNN learns it from the labels (0.71 at N = 200, 0.86 at N = 1,500). With 4 crops × 6 substances; untested with more.
- With missing parcels every model loses about 0.2; the analyst-side target does not help.

## 12. Farms, municipalities and sales records

`farms.enabled` (`impregnation/farms.py`, diagram in [MODELS.md](MODELS.md)): parcels are grouped into farms whose seat is in one of the municipalities of the tile (Voronoi cells, 1 km² by default, 5 per tile); a farm's parcels are drawn around its seat (range 800 m), so 59 % of them lie outside the seat municipality. Each farm uses each authorised substance or not (p = 0.6), with its own dose factor and date shift: the true deposit now varies between parcels of the same crop. Sales are recorded per seat municipality and substance (one year). Three analyst maps (`patch.substance_map.source`): the crop-level calendar (`calendar`), sales downscaled to parcels (`sales`: ensemble of 16 members, kernel range and use shares drawn from priors, mass conservation per municipality), and the true parcel practice (`parcel_truth`, best case). JEPA target view from the analyst map; Scaleway, 48 jobs. Without farms the generator output is unchanged byte for byte.

| map (truth: farm-level practice) | MIND + sub, N = 200 | JEPA, N = 50 | JEPA, N = 200 | CNN, N = 200 | CNN, N = 1,500 | oracle |
|---|---|---|---|---|---|---|
| no substance map | 0.23 | 0.13 | 0.19 | 0.18 | 0.31 | 0.81 |
| crop calendar | 0.39 | 0.40 | 0.44 | 0.37 | 0.44 | 0.81 |
| sales downscaled (1 km² municipalities) | 0.41 | 0.40 | 0.44 | 0.40 | 0.44 | 0.81 |
| sales, 3 km² municipalities * | 0.45 | 0.44 | 0.48 | 0.47 | 0.49 | 0.82 |
| sales, compact farms (300 m) * | 0.46 | 0.44 | 0.48 | 0.44 | 0.51 | 0.81 |
| true parcel practice | 0.69 | 0.69 | 0.72 | 0.70 | 0.76 | 0.81 |

\* these two scenarios change the truth (other municipalities or farm layout): compare them with the oracle, not row to row.

- **Farm heterogeneity is what limits the models**: with the true parcel practice they reach 0.69–0.76; with crop-level knowledge, 0.37–0.44. The gap between them (about 0.3) is the value of knowing what each farm does.
- **Downscaled sales recover almost none of that gap** (+0.00 to +0.03 over the crop calendar at 1 km²). With 59 % of the parcels outside the seat municipality, a municipality's sales say little about its own parcels.
- Larger municipalities and more compact farms help a little (0.45–0.48), because fewer parcels fall outside the seat municipality (35–42 %).
- All models are equal within noise here; the JEPA keeps a small lead at N = 50 except without a map.
- Limits: one year (no purchase–application lag, no stock), municipalities much smaller than real ones (tiles of 4.9 km²), farm practice independent of the substance chemistry, sales without error, ensemble mean only (the spread is not used yet).

## 13. Two-encoder model and a second species

Model: [MODELS.md](MODELS.md) section 7, code `learn/two_encoders.py`. Data: every individual has all 6 substances measured in hair (`measurement.panel`), the patches carry the drift footprint of each crop (`patch.crop_channels`, substance-blind), the model never sees a substance map nor a simulated track. N counts labelled individuals, each with 6 measurements, so N is not comparable with the one-substance-per-individual budgets of sections 2–12. Same 8-fold block CV; 2 network seeds averaged per model; reference: one Tobit per substance on the 12 MIND buffers + sex. Mean ± SD over folds of the mean over substances.

```bash
RUNNER=twoenc GEN_SET="measurement.panel=true patch.crop_channels=true" CV_ARGS="--loso" bash scaleway/submit.sh te-base-...
RUNNER=twoenc GEN_SET="... species_preset=two" CV_ARGS="--loso --cross-species" bash scaleway/submit.sh te-2sp-...
RUNNER=twoenc GEN_SET="... species_preset=two" CV_ARGS="--loso --no-species" bash scaleway/submit.sh te-2sp-nosp-...
```

**One species (wood mouse).** Within-substance Spearman with the true log concentration:

| N | MIND buffers | Multi-output CNN | Two encoders |
|---|---|---|---|
| 50 | 0.49 ± 0.06 | 0.67 ± 0.11 | **0.74 ± 0.09** |
| 200 | 0.58 ± 0.05 | **0.87 ± 0.03** | 0.85 ± 0.04 |
| 800 | 0.60 ± 0.05 | **0.91 ± 0.02** | 0.89 ± 0.03 |
| 1500 | 0.60 ± 0.05 | **0.91 ± 0.03** | 0.90 ± 0.03 |
| substance left out (whole pool) | – | 0.30 ± 0.07 | 0.33 ± 0.09 |

- The hair encoder helps only with few labels (N = 50: Spearman +0.06, i.e. 0.736 vs 0.672 before rounding; RMSE 1.98 vs 2.23). From N = 200 the prediction-only network is as good or slightly better (RMSE 0.82 vs 0.94 at N = 1500). From N = 200 the two-encoder model has the better-calibrated intervals (90 % coverage 0.89–0.93 vs 0.83–0.90); at N = 50 it under-covers (0.83 vs 0.87).
- The MIND buffers stop at 0.60: they carry no substance-specific information, while the networks learn the crop × substance pairing from the crop channels and the panel.
- A substance never seen in training is not predicted: Spearman 0.3, RMSE 4.4, coverage of the 90 % interval 0.29–0.36. Five training substances described by three chemical descriptors are too few to learn the chemistry → hair mapping (see the 12-substance run below).

**Twelve substances** (`substances.n=12`, 7 folds: fold 6 exceeded the 8 h job limit). Within-substance Spearman:

| N | MIND buffers | Multi-output CNN | Two encoders |
|---|---|---|---|
| 50 | 0.26 ± 0.05 | 0.47 ± 0.05 | **0.59 ± 0.11** |
| 200 | 0.34 ± 0.07 | **0.75 ± 0.06** | 0.74 ± 0.05 |
| 800 | 0.37 ± 0.07 | **0.84 ± 0.04** | 0.77 ± 0.04 |
| 1500 | 0.38 ± 0.07 | **0.86 ± 0.04** | 0.77 ± 0.04 |
| substance left out | – | 0.11 ± 0.13 | 0.19 ± 0.09 |

- More substances make every model worse at a given N (more crop × substance pairings to learn) and widen the gap at N = 50 in favour of the two encoders (0.59 vs 0.47).
- The two encoders plateau at 0.77 from N = 800 while the CNN keeps improving (RMSE 1.28 vs 0.79 at N = 1500): with 12 substances the alignment of z_in on the hair encoder (d = 16) constrains the input encoder. Their intervals stay the best calibrated (coverage 0.93–0.96).
- The left-out substance is still not predicted, and twice as many training substances do not help. This is by construction: in the simulator which crop receives which substance is drawn independently of the chemistry (`impregnation/substances.py`), so logKow, logKoa and DT50 cannot tell the decoder where an unseen substance is applied. The two encoders' intervals are wider and cover better (0.50 vs 0.26), but the ranking is near zero.

**Two species** (`species_preset=two`): half *Apodemus sylvaticus*, half *Crocidura russula*. The shrew factors are illustrative, not calibrated: home range × 0.05, nightly distance × 0.4, intake per unit deposit × 2 (insectivore), ke × 2 (high metabolic rate), khair × 1. Intake and elimination partly cancel: the mean true log hair concentration differs by 0.33 between the species (5.13 vs 4.80; 22 % vs 27 % censored).

| N | Model | Spearman, wood mouse | Spearman, shrew | RMSE pooled, species input | RMSE pooled, species hidden |
|---|---|---|---|---|---|
| 50 | Multi-output CNN | 0.63 | 0.60 | 2.42 | 2.43 |
| 50 | Two encoders | 0.69 | 0.69 | 2.15 | 2.13 |
| 1500 | Multi-output CNN | 0.91 | 0.87 | 0.83 | 0.93 |
| 1500 | Two encoders | 0.89 | 0.86 | 0.97 | 1.00 |
| 1500 | MIND buffers | 0.62 | 0.58 | 2.43 | 2.43 |

- Mixing species costs little: pooled Spearman at N = 1500 0.89 (CNN) and 0.88 (two encoders), against 0.91 and 0.90 with one species. The shrew is ranked slightly worse (−0.03), plausibly because its exposure comes from a small area around the nest that the 1 m patch resolves less robustly than the wider range of the wood mouse.
- The species input does not change the ranking (the Spearman of the no-species ablation is within 0.01); it corrects the level: pooled RMSE at N = 1500 0.83 vs 0.93 for the CNN. With this small level gap between species the gain is small; it would grow with species that differ more in level.
- The ordering of the models is the same as with one species: the two encoders lead at N = 50, the CNN from N = 200.

**Train on one species, predict the other** (`--cross-species`; the whole pool of one species, about 750 individuals, no species input; scored on each species of the held-out block):

| Trained on → scored on | CNN Spearman | CNN RMSE | CNN coverage 90 % | Two encoders Spearman | Two encoders RMSE | Two encoders coverage 90 % |
|---|---|---|---|---|---|---|
| wood mouse → wood mouse | 0.91 | 0.82 | 0.90 | 0.89 | 0.97 | 0.92 |
| shrew → wood mouse | 0.89 | 1.19 | 0.82 | 0.87 | 1.31 | 0.86 |
| shrew → shrew | 0.86 | 0.88 | 0.90 | 0.86 | 1.00 | 0.93 |
| wood mouse → shrew | 0.86 | 1.18 | 0.79 | 0.85 | 1.27 | 0.85 |

- The ranking transfers almost entirely (loss ≤ 0.005 for the shrew, about 0.02 for the wood mouse): in this simulator both species are exposed by the same landscape features, only their weights and the level differ.
- The level does not transfer: RMSE rises by about 0.3–0.4 and the 90 % intervals under-cover (0.79–0.86). A few labels of the target species, or a species token with traits (body mass, diet, home range) learned over several species, would be needed to fix the level.
- Caveat: the transfer is easy by construction (same movement model with scaled parameters, same PBK with scaled rates). Species that differ in habitat use or activity rhythm would test it properly.

Outputs: `outputs_cv_te-base-2026-12-04`, `outputs_cv_te-subs12-2026-12-05`, `outputs_cv_te-2sp-2026-12-04`, `outputs_cv_te-2sp-nosp-2026-12-04` (`fold_k/results.csv`, column `species`: `all` or the species scored).

## 14. Next steps

Done on 2026-12-04/05: substance-specific channel (section 8), seeds and heads (9), degraded maps (10), JEPA target view from the analyst map (11), farms and sales downscaling, first version (12), Stan inside the Scaleway image, two-encoder model and a second species (13).

**A. Substance-specific inputs**

1. **Sales downscaling, next versions** (section 12 is version 1). In order:
   - use the spread of the ensemble, not only its mean: spread channel, or one member per epoch as data augmentation (also for the JEPA target view);
   - several years: purchase–application lag, stock, multi-year rotations, accumulation of persistent substances;
   - realistic municipality sizes (10–20 km²): a coarse regional layer around the 1 m tiles;
   - farm practice that depends on farm type and on the substance (not independent draws), sales with recording errors and postal codes instead of municipalities;
   - calibrate the downscaling parameters (kernel range, use shares, lag) from the hair data in a hierarchical model (simulation-based inference);
   - review earlier maps of treatment intensity built from sales records and the real sources (sales by buyer postal code, parcel crop register, authorised uses, crop-practice surveys) before going further.
   What section 12 already says: the value is in knowing what each farm does (0.44 → 0.72); municipal sales give almost none of it, so the next versions should look for farm-level information (farm structure, declared practices) as much as refine the downscaling.
2. **Calibrate** the exposure spread and the deposit-map quality on field data before any further design study on noise or censoring.

**B. Learning**

3. **Let the JEPA learn the crop × substance pairing honestly.** *Done in section 15: crop-resolved target + per-substance slopes; fine-tuning does not help.* Under "regional use only" the CNN learns it from the labels and the JEPA cannot (section 11). Options: substance as an input token interacting with the patch inside the context encoder; fine-tune the pre-trained encoder on the labels (semi-supervised) instead of freezing it; compare with the CNN at equal budgets.
4. **Seed ensemble in the Stan GLM** (the ensemble is currently scored with a Tobit MAP head): GLM on the concatenated seeds with a shrinkage prior, or averaging of the per-seed posterior predictions.
5. Fixed analytical LOD; more substances and more crops; leave-one-substance-out evaluation (also tests whether the CNN's learnt crop × substance pairing transfers).

**C. Realism and infrastructure**

6. Replay real MULOT/GAMA tracks and spacemodR landscapes through the same CV (the design runner supports external scenarios; they need at least two blocks).
7. Scaleway: the organisation quota is 100 parallel jobs; submit scenarios in batches. cmdstanr/CmdStan remains an option locally when disk space allows.
8. Site logbook entry and figures for sections 8–13; benchmark figures in the site; add the two-encoder model to the benchmark figure (`tools/make_benchmark.py`, which needs a common label unit: the panel counts individuals with 6 measurements).
9. Two-encoder jobs take 2–8 h per fold on 4 vCPU (12 substances: fold 6 exceeded 8 h and is missing). Split a fold into several jobs (label budgets, LOSO, cross-species) or reduce `--steps`; rerun fold 6 of the 12-substance scenario if all 8 folds are needed.
10. The JEPA pipeline (`run_cv.py`, `fit_stan_cv.R`) ignores the species: add it as a covariate (GLM) and a token (CNN, JEPA head) before running two-species scenarios there.

**D. Longer term**

11. Two-encoder model, version 2 (version 1 in section 13): a substance token that includes its authorised uses (crops, number of applications), which are public, so that the left-out-substance test becomes possible; a wider latent or a weaker alignment term for many substances; species described by traits instead of a one-hot token, species that differ in habitat use and activity rhythm, a few target-species labels for cross-species transfer, and the hair encoder used as a pre-training stage on unlabelled panels.

## 15. Can the JEPA learn which crop receives which substance?

Follow-up of section 14, item B.3. Under "regional use only" (section 11) the JEPA fell behind the CNN (0.41 vs 0.71 at N = 200). Two bottlenecks were possible:

1. **The target.** A JEPA latent only holds what its target view asks it to predict. With a regional map, the deposit read along the track is the same function of the drift footprint for every crop, so nothing pushes the latent to tell "time near rapeseed" from "time near maize".
2. **The head.** Even with such a latent, a linear head on (s_hat, chemistry) cannot say "the rapeseed dimension matters for substance 3 only": that is an interaction.

**What was added** (code: `generate.py`, `impregnation/engine.py`, `learn/run_cv.py`, `learn/eval_seeds.py`):

- `tracks.crop_channels`: four track channels `crop_fp_<crop>`, the drift footprint of each conventional crop at the animal's position, hour by hour. Substance-blind; a movement simulator fed with the public crop register produces them. Off by default (generator output unchanged byte for byte).
- JEPA variant `crops`: the honest analyst target view (section 11) plus these four channels. Six seeds, ensemble of the per-seed predictions as before.
- Head `inter` (`eval_seeds.py --inter`): linear Tobit MAP with, for every feature, one slope per substance shrunk towards the common slope (prior SD of the deviations = 0.5 × prior SD of the main slopes), plus a substance intercept.
- Fine-tuning (`run_cv.py --finetune honest crops`): the context encoder of the seed chosen by the label-free rule (largest validation effective rank) initialises the supervised CNN, trained on the N labels like the CNN, encoder learning rate × 0.3.
- Every model's patch carries the four crop channels (`patch.crop_channels`), so the CNN sees the same inputs. This is why the CNN numbers differ slightly from section 11 (regional use: 0.47 vs 0.54 at N = 50, 0.76 vs 0.71 at N = 200, 0.88 vs 0.86 at N = 1,500).

Two scenarios, 8 folds each, Scaleway (16 jobs, 1.2–2.7 h each): `jc-region` (map: regional use only) and `jc-exact` (map: exact calendar, control). Within-substance Spearman, mean ± SD over folds:

**Regional use only (`jc-region`)**

| model | head | N = 50 | N = 200 | N = 1,500 |
|---|---|---|---|---|
| MIND buffers | linear | 0.38 ± 0.13 | 0.49 ± 0.07 | 0.50 ± 0.08 |
| JEPA honest target | linear | 0.35 ± 0.15 | 0.40 ± 0.13 | 0.43 ± 0.12 |
| JEPA honest target | inter | 0.34 ± 0.15 | 0.41 ± 0.14 | 0.49 ± 0.13 |
| JEPA crops target | linear | 0.45 ± 0.12 | 0.53 ± 0.07 | 0.55 ± 0.07 |
| **JEPA crops target** | **inter** | **0.65 ± 0.09** | **0.84 ± 0.03** | 0.87 ± 0.03 |
| JEPA crops target | MLP | 0.48 ± 0.08 | 0.71 ± 0.11 | 0.87 ± 0.03 |
| CNN | – | 0.47 ± 0.10 | 0.76 ± 0.03 | **0.88 ± 0.03** |
| fine-tuned JEPA, honest | – | 0.39 ± 0.19 | 0.74 ± 0.06 | 0.86 ± 0.02 |
| fine-tuned JEPA, crops | – | 0.41 ± 0.12 | 0.74 ± 0.04 | 0.86 ± 0.02 |

**Exact calendar (`jc-exact`, control)**

| model | head | N = 50 | N = 200 | N = 1,500 |
|---|---|---|---|---|
| JEPA honest target | linear | **0.83 ± 0.05** | **0.84 ± 0.04** | 0.85 ± 0.04 |
| JEPA crops target | linear | 0.55 ± 0.08 | 0.59 ± 0.07 | 0.59 ± 0.06 |
| JEPA crops target | inter | 0.66 ± 0.11 | 0.84 ± 0.04 | 0.87 ± 0.03 |
| CNN | – | 0.70 ± 0.05 | 0.79 ± 0.07 | **0.89 ± 0.02** |
| fine-tuned JEPA, honest | – | 0.71 ± 0.13 | 0.83 ± 0.06 | 0.88 ± 0.03 |

**Reading**

- **Both bottlenecks were real.** Changing the head alone does nothing (honest target: 0.40 → 0.41 at N = 200). Changing the target alone helps a little (0.40 → 0.53). Changing both gives 0.84: the crop-resolved latent holds the exposure to each crop, and the per-substance slopes learn from the labels which crop counts for which substance. In the 2 × 2 grid, the gain comes from the combination.
- **With crops target + inter head, the JEPA becomes the most label-efficient model under regional use.** It beats the CNN in 7 of 8 folds at N = 50 (0.65 vs 0.47) and in 8 of 8 at N = 200 (0.84 vs 0.76); at N = 1,500 the CNN catches up (0.88 vs 0.87, the JEPA ahead in 2 of 8 folds). Section 11's diagnosis is reversed: the JEPA can learn the pairing, as long as the target separates the crops and the head can express the interaction.
- **The target decides what the 8 latent dimensions keep.** With an exact calendar, the honest target with a linear head stays best at small N (0.83 at N = 50): its latent holds the substance's own deposit, which the map already gives. The crops target spends its dimensions on per-crop footprints and ignores the map, so it needs labels to rebuild the pairing (0.66 at N = 50; equal from N = 200). Its result is the same whether the map is exact or regional (0.65 vs 0.66). Neither target is best everywhere.
- **Concatenating both latents is not free** (check on the saved embeddings, 6 seeds, not in the CSV files): with the inter head at N = 50, 16 dimensions × 6 substances overfit (Spearman 0.62 regional / 0.72 exact, 90 % coverage 0.05); with a linear head it behaves like the honest target (0.42 / 0.82).
- **The inter head is badly calibrated with few labels.** 90 % coverage at N = 50 is 0.39 (crops), 0.49 (honest); at N = 200 it is 0.82, at N = 1,500 0.90. With about 60 parameters for 50 censored values, the MAP underestimates sigma. Rankings are usable at N = 50, intervals are not. A full Bayesian fit with the shrinkage estimated (hierarchical slopes in Stan, as in `fit_stan_cv.R`) is the obvious fix.
- **Fine-tuning does little better than the CNN trained from scratch**: no gain under regional use (0.74 vs 0.76 at N = 200, 0.86 vs 0.88 at N = 1,500), a small one with the exact calendar (0.83 vs 0.79 at N = 200), whichever target was used in pre-training. At small N it does worse than the frozen encoder with a good head. Here the pre-training is useful as a frozen representation, not as an initialisation.
- The label-free seed rule picks the same seed of the crops variant in 6 of 8 folds (seed 2), while it varies for the honest variant. Selecting one seed costs 0.03–0.12 against the ensemble with the inter head (0.53 vs 0.65 at N = 50): keep the ensemble.

Outputs: `outputs_cv_jc-region-2026-12-08`, `outputs_cv_jc-exact-2026-12-08` (`seeds_summary.csv`, `seeds_results.csv`, `fold_k/{cnn,ft}_predictions.csv`; Stan fits of the honest variant in `fold_k/stan_results.csv`).

```bash
BASE="patch.substance_channel=true patch.crop_channels=true tracks.crop_channels=true"
CV="--variants honest crops --seeds 0 1 2 3 4 5 --finetune honest crops --target-deposit analyst"
GEN_SET="$BASE patch.substance_map.use=region" CV_ARGS="$CV" bash scaleway/submit.sh jc-region-...
GEN_SET="$BASE" CV_ARGS="$CV" bash scaleway/submit.sh jc-exact-...
.venv/bin/python learn/eval_seeds.py --cv learn/outputs_cv_jc-region-... --meta data/jc-region-.../metadata.csv --inter
```

**Next, for the JEPA**

1. Hierarchical Bayesian head (per-substance slopes, shrinkage estimated) in Stan: fixes the calibration of the inter head at small N and replaces the fixed tau = 0.5.
2. A target that keeps both pieces of information: the substance's own deposit and the per-crop footprints, with a wider latent (d = 16) or a latent split into a substance part and a crop part; check that the exact-calendar case no longer pays for it at N = 50.
3. Rerun the farm scenarios (section 12) with the crops target: there the deposit varies between farms of the same crop, which per-crop footprints cannot express.
4. Choose the target without labels: compare the two variants' validation prediction loss or effective rank, and check whether that choice matches the better variant.

## 16. Hierarchical per-substance head in Stan

Follow-up of section 15. The `inter` head of section 15 was a MAP fit with a fixed shrinkage (tau = 0.5): good rankings, but 90 % intervals that held the true value only 39 % of the time at N = 50. Here the same idea is fitted as a full Bayesian model (`stan/glm_censored_hier.stan`, `fit_stan_hier.R`):

    mu_i = alpha + a[s_i] + X_i beta + Z_i delta[s_i]
    a[s] ~ normal(0, tau_a),   delta[s, k] ~ normal(0, tau[k])
    tau_a ~ half-normal(0, y_scale),   tau[k] ~ half-normal(0, 0.5 y_scale)

X = (s_hat of the crops variant, chemistry, sex), Z = s_hat; the shrinkage tau is estimated per latent dimension, and MCMC (rstan, 4 chains × 500 draws) carries the uncertainty of the ~60 parameters into the predictions. One fit per seed; the ensemble pools the posterior draws of the 6 seeds (its interval includes the disagreement between seeds). Control: the same covariates with one common slope (`pooled`, `glm_censored.stan`). 1,152 fits on Scaleway (`RUNNER=hier`, 16 jobs, ~50 min each, reading the embeddings of section 15 from the bucket). Max R-hat 1.04, min bulk ESS 101; 5 (regional) and 48 (exact) divergent transitions out of about 576,000 draws per scenario.

Within-substance Spearman / 90 % coverage of the true value / mean log predictive density, ensemble of 6 seeds, mean over 8 folds:

**Regional use only (`jc-region`)**

| head on the crops latent | N = 50 | N = 200 | N = 1,500 |
|---|---|---|---|
| **Stan, per-substance slopes, tau estimated** | **0.67 / 0.93 / −1.92** | **0.83 / 0.93 / −1.58** | 0.87 / 0.92 / −1.46 |
| MAP, per-substance slopes, tau = 0.5 (section 15) | 0.65 / 0.39 / −13.1 | 0.84 / 0.82 / −1.67 | 0.87 / 0.90 / −1.46 |
| Stan, common slope | 0.45 / 0.93 / −2.22 | 0.53 / 0.95 / −2.12 | 0.55 / 0.95 / −2.07 |
| CNN (reference) | 0.47 / 0.84 / −2.50 | 0.76 / 0.90 / −1.91 | **0.88 / 0.96 / −1.35** |

**Exact calendar (`jc-exact`)**

| model | N = 50 | N = 200 | N = 1,500 |
|---|---|---|---|
| Stan, per-substance slopes (crops latent) | 0.71 / 0.93 / −1.87 | 0.84 / 0.92 / −1.56 | 0.87 / 0.91 / −1.44 |
| MAP, per-substance slopes, tau = 0.5 | 0.66 / 0.38 / −15.5 | 0.84 / 0.81 / −1.71 | 0.87 / 0.89 / −1.44 |
| honest latent, linear head (section 15) | **0.83 / 0.82 / −1.69** | 0.84 / 0.91 / −1.46 | 0.85 / 0.94 / −1.43 |
| CNN | 0.70 / 0.73 / −2.63 | 0.79 / 0.92 / −1.75 | **0.89 / 0.98 / −1.32** |

**Reading**

- **Calibration is fixed.** The 90 % intervals hold the true value 91–93 % of the time at every budget, against 38–39 % for the MAP head at N = 50. The log predictive density at N = 50 goes from −13 to −1.9: the MAP head was not only too narrow, it was confidently wrong on some individuals. The cause was the point estimate, not the model: with ~60 parameters and 50 censored values, a single best fit underestimates the noise; averaging over the posterior does not.
- **The rankings do not change** (0.67 vs 0.65 at N = 50, hierarchical ahead in 4 of 8 folds; equal from N = 200). The hierarchy brings honest uncertainty, not a better point prediction.
- **Against the CNN**, under regional use, the JEPA with this head ranks better in 8 of 8 folds at N = 50 and N = 200, and its mean predictive density is better (−1.92 vs −2.50 at N = 50). From N = 800 the CNN catches up; at N = 1,500 it is ahead on every metric on average, and on ranking in 7 of 8 folds.
- **The per-substance slopes are what matters, not the Bayesian fit**: with a common slope the same Stan model stays at 0.45–0.55. The gain of section 15 is confirmed with the uncertainty properly accounted for.
- **What tau says.** The posterior mean of the slope deviations grows with the labels (mean over dimensions 0.97 at N = 50, 1.39 at N = 1,500, the largest dimension near 3, on a log scale where y has SD ≈ 3): the data ask for strongly substance-specific slopes on some latent dimensions, i.e. the crop × substance pairing. At N = 50 tau stays close to its prior (half-normal mean ≈ 1.2): with so few labels the prior sets the amount of shrinkage, and a prior-sensitivity check is needed before relying on the N = 50 intervals.
- Pooling the draws of the 6 seeds is better than a single seed (0.67 vs 0.64 for the mean seed at N = 50, coverage 0.93 vs 0.90).
- With an exact calendar the conclusion of section 15 is unchanged: the honest latent with a linear head stays best at N = 50 (0.83), but its intervals under-cover (0.82); fitting it in Stan as well would give the fair comparison.

Outputs: `outputs_cv_jc-{region,exact}-2026-12-08/stan_hier_crops_{results,summary}.csv` and `fold_k/stan_hier_crops.csv` (per seed and ensemble; diagnostics and tau posterior means).

```bash
RUNNER=hier CV_ARGS="variant=crops" bash scaleway/submit.sh jc-region-2026-12-08   # reads the fold outputs in the bucket
bash scaleway/fetch.sh jc-region-2026-12-08
Rscript learn/fit_stan_hier.R cv=learn/outputs_cv_jc-region-2026-12-08 meta=data/jc-region-2026-12-08/metadata.csv variant=crops
```

**Next, for the JEPA** (updates the list of section 15)

1. Prior sensitivity of tau at small N (half-normal scale 0.25, 0.5, 1 × y_scale) and the honest latent in Stan, for a calibrated comparison in the exact-calendar case.
2. A target that keeps both the substance's own deposit and the per-crop footprints (section 15, item 2), now with this head.
3. Farm scenarios (section 12) with the crops target and this head.
4. Label-free choice of the target.

## 17. Prior sensitivity of the hierarchical head, and the honest latent in Stan

Follow-up of section 16 (its items 1). Two questions: (a) at N = 50 the posterior of tau stayed close to its prior; do the predictions depend on that prior? (b) With an exact calendar, the honest latent with a linear MAP head was best at N = 50 but under-covered; does it stay best once fitted in Stan? `fit_stan_hier.R` now takes `tau_scale` (scale of the half-normal prior on tau, in units of y_scale; 0.5 in section 16). 32 Scaleway jobs (`RUNNER=hier`), reading the embeddings of section 15 from the bucket:

```bash
RUNNER=hier CV_ARGS="variant=crops tau_scale=0.25,1,2 budgets=50,100,200,400 pooled=0" bash scaleway/submit.sh jc-region-2026-12-08
RUNNER=hier CV_ARGS="variant=honest" bash scaleway/submit.sh jc-region-2026-12-08
```

**(a) Prior scale of tau, crops latent, hierarchical head** (ensemble of 6 seeds, mean over 8 folds; within-substance Spearman / 90 % coverage / interval width / lpd / posterior mean of tau)

| scenario, N | tau_scale 0.25 | 0.5 (section 16) | 1 | 2 |
|---|---|---|---|---|
| regional, 50 | 0.67 / 0.93 / 9.3 / −1.91 / 0.63 | 0.67 / 0.93 / 10.3 / −1.92 / 0.97 | 0.67 / 0.94 / 11.5 / −1.94 / 1.37 | 0.67 / 0.94 / 12.6 / −1.96 / 1.75 |
| regional, 200 | 0.83 / 0.93 / 6.2 / −1.58 / 0.67 | 0.83 / 0.93 / 6.3 / −1.58 / 0.86 | 0.83 / 0.93 / 6.3 / −1.58 / 1.02 | 0.83 / 0.92 / 6.3 / −1.58 / 1.12 |
| exact, 50 | 0.70 / 0.93 / 9.0 / −1.86 / 0.62 | 0.71 / 0.93 / 9.9 / −1.87 / 0.97 | 0.70 / 0.94 / 11.2 / −1.90 / 1.39 | 0.70 / 0.94 / 12.4 / −1.92 / 1.80 |
| exact, 200 | 0.84 / 0.92 / 5.7 / −1.56 / 0.66 | 0.84 / 0.92 / 5.7 / −1.56 / 0.85 | 0.84 / 0.92 / 5.8 / −1.56 / 1.00 | 0.84 / 0.92 / 5.8 / −1.56 / 1.09 |

- **The rankings and the coverage do not depend on the prior** (Spearman within ±0.01, coverage 0.93–0.94 at N = 50 for scales 0.25 to 2). The conclusions of section 16 hold.
- **tau itself is not identified at N = 50**: its posterior mean follows the prior (0.63 → 1.75 when the prior scale goes 0.25 → 2). With 50 labels and 6 substances, there are about 8 labels per substance (about 6 above the LOD), too few to measure how much the slopes differ. What the data do pin down is the prediction: a wider prior gives wider intervals (9.3 → 12.6 on the log scale) with the same coverage and an almost equal lpd (−1.91 → −1.96), so a tighter prior is slightly better, not worse. From N = 200 the prior no longer matters (width 6.2–6.3, tau 0.67–1.12).
- **Sampling** gets harder with a wide prior: 2 / 3 / 37 / 272 divergent transitions (regional, N ≤ 400, all seeds and folds) for scales 0.25 / 0.5 / 1 / 2, and 15 / 41 / 189 / 252 with the exact calendar. Scale 0.5 (default) or 0.25 is the right choice.

**(b) Honest latent in Stan** (same metrics, ensemble of 6 seeds; `pooled` = common slope, i.e. the Bayesian version of the linear head of section 15)

| model | N = 50 | N = 200 | N = 400 | N = 1,500 |
|---|---|---|---|---|
| *Exact calendar* | | | | |
| honest, common slope | **0.83 / 0.93 / −1.61** | **0.84 / 0.95 / −1.47** | 0.84 / 0.95 / −1.45 | 0.85 / 0.95 / −1.44 |
| honest, per-substance slopes | 0.82 / 0.94 / −1.68 | 0.83 / 0.94 / −1.45 | 0.84 / 0.93 / −1.42 | 0.85 / 0.93 / −1.37 |
| crops, per-substance slopes (section 16) | 0.71 / 0.93 / −1.87 | 0.84 / 0.92 / −1.56 | 0.85 / 0.91 / −1.51 | **0.87** / 0.91 / −1.44 |
| honest, linear MAP head (section 15) | 0.83 / 0.82 / −1.69 | 0.84 / 0.91 / −1.46 | | 0.85 / 0.94 / −1.43 |
| *Regional use only* | | | | |
| honest, common slope | 0.35 / 0.90 / −2.30 | 0.40 / 0.95 / −2.16 | 0.41 / 0.94 / −2.15 | 0.43 / 0.95 / −2.13 |
| honest, per-substance slopes | 0.35 / 0.90 / −2.28 | 0.43 / 0.93 / −2.13 | 0.46 / 0.94 / −2.10 | 0.48 / 0.94 / −2.07 |
| crops, per-substance slopes (section 16) | **0.67 / 0.93 / −1.92** | **0.83 / 0.93 / −1.58** | **0.85 / 0.92 / −1.53** | **0.87 / 0.92 / −1.46** |

- **With an exact calendar the honest latent stays best at small N, now with calibrated intervals**: common slope, N = 50: 0.83, coverage 0.93 (0.82 for the MAP head), lpd −1.61. It beats the crops latent with per-substance slopes in 8 of 8 folds at N = 50, on ranking and on lpd. The crops latent catches up at N = 200 and ranks better from N = 400 (5 of 8 folds; 7 of 8 at N = 1,500), but its lpd stays equal or worse. The analyst's map then carries the pairing; the honest target already holds it, and a common slope is enough.
- **Under regional use the honest latent cannot recover the pairing, whatever the head**: per-substance slopes add only 0.05 (0.43 → 0.48 at N = 1,500). What is missing is in the latent, not in the head (section 15).
- So the choice of target depends on how precise the analyst's map is: **honest + common slope** when the map knows which crop receives which substance, **crops + per-substance slopes** when it does not. In both cases the Stan head gives calibrated intervals (coverage 0.90–0.95 at every N).
- Diagnostics: the common-slope fits are clean (no divergence). The honest latent with per-substance slopes mixes badly with the exact calendar (272 divergences, R-hat up to 1.6 for some seeds): its tau goes towards 0 (0.35–0.70), the classical funnel. It is not needed there (the common slope is as good), but its exact-calendar numbers are less reliable than the others.

Outputs: `outputs_cv_jc-{region,exact}-2026-12-08/stan_hier_{crops_tau0.25,crops_tau1,crops_tau2,honest}_{results,summary}.csv` and the per-fold `fold_k/stan_hier_*.csv`. (The job logs of this section overwrote each other in the bucket; the committed `logs/hier_fold_k.log` are those of section 16. `scaleway/entrypoint.sh` now names the hier logs after the variant and options.)

**Next, for the JEPA** (replaces the list of section 16)

1. A target that keeps both the substance's own deposit and the per-crop footprints (d = 16 or a split latent), to get the honest result with an exact map and the crops result without, from a single pre-training.
2. Label-free choice between the two targets (e.g. effective rank or predictive fit of the self-supervised task), if the combined target does not settle it.
3. Farm scenarios (section 12) with the crops target and the hierarchical head.
4. A head that switches between common and per-substance slopes by itself (e.g. a horseshoe or regularised prior on tau), so that the honest latent does not need a separate common-slope fit.

## 18. Split latent: both targets in one head

Follow-up of section 17 (its "Next" item 1). Neither target was best everywhere: with an exact calendar the honest latent with a common slope won at N = 50 (0.83), under regional use the crops latent with per-substance slopes won (0.67), and picking the wrong one cost 0.12 or 0.32. A first test without a new pre-training: give the Stan head both latents of the same seed, with a structure that matches what each one holds. `fit_stan_hier.R` takes two new variants:

- `split`: X = [honest latent (8), crops latent (8), chemistry, sex], Z = crops latent only. The honest part (the substance's own deposit) keeps one slope for all substances; only the crops part (per-crop footprints) gets per-substance slopes, partially pooled as in section 16 (tau_scale 0.5).
- `concat`: same X, per-substance slopes on all 16 dimensions (the version that overfitted with the MAP head of section 15).

Run locally (N = 50 and 200, 8 folds, both scenarios, 6 seeds, ensemble of the posterior draws; about 1 min per fit):

```bash
Rscript learn/fit_stan_hier.R cv=learn/outputs_cv_jc-region-2026-12-08 meta=data/jc-region-2026-12-08/metadata.csv variant=split budgets=50,200
```

Within-substance Spearman / 90 % coverage / lpd, mean over 8 folds:

| head | exact, N = 50 | exact, N = 200 | regional, N = 50 | regional, N = 200 |
|---|---|---|---|---|
| honest, common slope (section 17) | **0.83** / 0.93 / **−1.61** | 0.84 / 0.95 / −1.47 | 0.35 / 0.90 / −2.30 | 0.40 / 0.95 / −2.16 |
| crops, per-substance slopes (section 16) | 0.71 / 0.93 / −1.87 | 0.84 / 0.92 / −1.56 | **0.67** / 0.93 / **−1.92** | **0.83** / 0.93 / −1.58 |
| **split** | 0.80 / 0.95 / −1.70 | **0.85** / 0.94 / **−1.36** | 0.63 / 0.94 / −1.95 | **0.83** / 0.93 / **−1.55** |
| concat | 0.80 / 0.96 / −1.77 | **0.85** / 0.94 / −1.36 | 0.63 / 0.94 / −1.99 | **0.83** / 0.94 / −1.55 |
| split latent, common slope | 0.82 / 0.95 / −1.63 | 0.84 / 0.95 / −1.43 | 0.42 / 0.92 / −2.23 | 0.56 / 0.94 / −2.07 |

- **The split latent removes most of the cost of choosing the target.** At N = 50 it is 0.03–0.04 below the better target of each scenario (0.80 vs 0.83 exact, 0.63 vs 0.67 regional), against 0.12–0.32 for the wrong target. No label is spent on the choice.
- **From N = 200 it matches the best head on ranking and is better on lpd in 8 of 8 folds in both scenarios** (−1.36 vs −1.47 exact, −1.55 vs −1.58 regional). Coverage stays at 0.93–0.95.
- **It never beats the better target at N = 50**: 0 of 8 folds against the honest latent with an exact calendar, 2 of 8 against the crops latent under regional use (fold 6 is poor for the split head, 0.33). Eight extra columns with per-substance slopes cost a little when there are about 8 labels per substance.
- **The structure matters for sampling, not for the scores.** `concat` gives the same numbers but samples badly (124 and 216 divergent transitions over the 8 folds × 6 seeds, R-hat up to 1.49), whereas `split` stays clean (23 and 3, R-hat ≤ 1.05).
- With a common slope only, the split latent behaves like the honest latent (it cannot use the crops part without per-substance slopes): the per-substance slopes on the crops part are what recovers the pairing under regional use.

Outputs: `outputs_cv_jc-{region,exact}-2026-12-08/stan_hier_{split,concat}_{results,summary}.csv` and the per-fold `fold_k/stan_hier_{split,concat}.csv`.

**Next, for the JEPA** (replaces the list of section 17)

1. A regularised (horseshoe-type) prior on the per-substance deviations, dimension by dimension, on the split latent: let the data switch off the per-substance slopes that are not needed, to close the 0.03–0.04 gap at N = 50.
2. A single pre-training with a double target (substance deposit + per-crop footprints, d = 16, or two latent heads), instead of two pre-trainings put side by side.
3. Farm scenarios (section 12) with the split latent and the hierarchical head.
4. Larger budgets (N = 400, 1,500) for the split head, on Scaleway.

## 19. Code review, corrections, and a fair tabular baseline (MIND + per-crop buffers)

An external review of the code and of the modelling choices (a large language model given the whole repository; every point below was checked in the code before acting on it) found the following.

**Corrections** (2026-12-09):

| point | status | change |
|---|---|---|
| `--target-deposit` defaulted to `true` (the true deposit field, the leak removed in section 11) in `run_cv.py` and `train_jepa.py` | true; every run since section 11 passed `analyst` explicitly | default is now `analyst` (sections 2–10 used `true`) |
| MAP heads (`eval_seeds.py`): the seed ensemble (and the MLP restarts) used sigma = RMS of the member sigmas, ignoring the spread of the member means | true | Gaussian moment match of the mixture: variance = mean member variance + variance of the member means |
| `eval_seeds.py --inter`: per-substance slopes also on chemistry and sex (chemistry is constant within a substance) | true | per-substance slopes on the latent (or the MIND buffers) only |
| censored log-likelihood `cdf().clamp_min(1e-12).log()` in `eval_seeds.py` and `two_encoders.py`: zero gradient in the far tail | true | `torch.special.log_ndtr` (already used in `jepa/losses.py`) |
| `fit_stan_cv.R`, `fit_stan_hier.R` ignore the species | true (known, section 14 item 10) | stop with a message on data with several species |
| hourly position in the target view = position at the last 10-min step of the hour, while the other channels are hourly means | true, small | not changed (it would change every generated data set) |
| LOD = 25 % quantile over all 2,000 individuals, test blocks included | true, small here (blocks are i.i.d.) | not changed; a fixed analytical LOD is in the next scenarios |
| context encoder: global average pooling of the last feature map loses the distance to the nest | true | a model to test (next steps) |

The Stan heads (sections 16–18) pool the posterior draws of the seeds and were not affected. The MAP heads of section 15 rerun with the corrections (`seeds_v2_{results,summary}.csv`, linear and inter heads, no MLP), ensembles of 6 seeds, regional use / exact calendar:

| head, N = 50 | Spearman before → after | 90 % coverage before → after | lpd before → after |
|---|---|---|---|
| crops latent, inter, regional | 0.65 → 0.68 | 0.39 → 0.73 | −13.1 → −2.50 |
| crops latent, inter, exact | 0.66 → 0.69 | 0.38 → 0.67 | −15.5 → −2.66 |
| honest latent, inter, exact | 0.78 → 0.79 | 0.47 → 0.78 | −7.7 → −1.95 |
| honest latent, linear, exact | 0.83 → 0.83 | 0.82 → 0.86 | −1.69 → −1.65 |

Most of the under-coverage of the inter head reported in section 15 (0.39) came from the way the seeds were combined; a fully Bayesian fit is still needed for nominal coverage (Stan: 0.93). Rankings change by at most 0.03; at N ≥ 200 the changes are within ±0.01. The MAP inter head on the MIND buffers stays broken at N = 50 (coverage 0.07): too many slopes for the labels.

**MIND + per-crop buffers.** Since section 15 every learned model sees the four crop channels, but the MIND buffers did not: the JEPA's lead over MIND under regional use (0.83 vs 0.49 at N = 200) mixed the value of the representation with the value of the information. `mind_buffers` (`impregnation/features.py`) now also writes, when `patch.crop_channels` is on, `crop_fp_mean_<crop>_<r>`: the mean drift footprint of each conventional crop in the 20, 100 and 500 m discs (the layer of the patch crop channels; substance-blind). `fit_stan_hier.R variant=mindcrops`: X = [MIND buffers (12), substance-map buffers `ppp_sub_mean_r` (3), per-crop buffers (12), chemistry, sex], Z = the 12 per-crop buffers, same hierarchical head; one fit per fold and budget. The columns were added to the metadata of section 15 by regenerating it with `--metadata-only` (all other columns identical, except one individual out of 2,000 that differs by 0.003 on the log scale, numerical libraries) and merging them.

Within-substance Spearman / 90 % coverage / lpd, mean over 8 folds:

| model | N = 50 | N = 200 | N = 1,500 |
|---|---|---|---|
| *Regional use only* | | | |
| MIND buffers, linear (section 15) | 0.38 | 0.49 | 0.50 |
| MIND + per-crop buffers, common slope | 0.30 / 0.92 / −2.38 | 0.49 / 0.93 / −2.09 | 0.54 / 0.92 / −2.02 |
| **MIND + per-crop buffers, hierarchical** | 0.56 / 0.96 / −2.18 | 0.82 / 0.90 / −1.57 | 0.86 / 0.89 / −1.43 |
| JEPA crops, hierarchical (section 16) | **0.67** / 0.93 / **−1.92** | **0.83** / 0.93 / −1.58 | **0.87** / 0.92 / −1.46 |
| JEPA split (section 18) | 0.63 / 0.94 / −1.95 | **0.83** / 0.93 / **−1.55** | |
| *Exact calendar* | | | |
| MIND + per-crop buffers, common slope | 0.58 / 0.94 / −2.16 | 0.76 / 0.93 / −1.78 | 0.82 / 0.92 / −1.71 |
| **MIND + per-crop buffers, hierarchical** | 0.63 / 0.97 / −2.13 | 0.82 / 0.91 / −1.59 | 0.86 / 0.89 / −1.45 |
| JEPA honest, common slope (section 17) | **0.83** / 0.93 / **−1.61** | 0.84 / 0.95 / −1.47 | 0.85 / 0.95 / **−1.44** |
| JEPA split (section 18) | 0.80 / 0.95 / −1.70 | **0.85** / 0.94 / **−1.36** | |

- **Most of the JEPA's lead over MIND came from the information, not from the representation.** Given per-crop buffers and per-substance slopes, MIND goes from 0.49 to 0.82 at N = 200 under regional use, against 0.83 for the JEPA (the JEPA ranks better in 6 of 8 folds, but MIND has the better lpd in 5 of 8); at N = 1,500, 0.86 vs 0.87 (JEPA ahead in 5 of 8 folds on ranking, 3 of 8 on lpd).
- **The JEPA's own contribution is at small N.** At N = 50 it leads in 8 of 8 folds on ranking and on lpd in both scenarios: 0.67 vs 0.56 under regional use, 0.83 vs 0.63 with an exact calendar. The pre-training compresses the landscape into 8 numbers without labels; the GLM has to estimate 12 per-substance slopes from about 8 labels per substance, and its sampler struggles there (46–64 divergent transitions on average per fold at N = 50, R-hat up to 1.5).
- **With an exact calendar the honest JEPA keeps a clear lead up to N = 200 on lpd** (−1.47 vs −1.59, 8 of 8 folds): its target reads the substance's own deposit along the simulated tracks, a movement-weighted summary that disc averages of the substance map do not match (MIND + buffers, common slope: 0.76 at N = 200).
- The per-substance slopes are what matters for MIND too: with a common slope, the per-crop buffers do not help under regional use (0.49 at N = 200), exactly as for the JEPA in section 15.
- MIND + per-crop buffers is now the baseline every JEPA variant must beat; the site and the benchmark use it.

Outputs: `outputs_cv_jc-{region,exact}-2026-12-08/stan_hier_mindcrops_{results,summary}.csv`, `fold_k/stan_hier_mindcrops.csv`, `seeds_v2_{results,summary}.csv`.

```bash
.venv/bin/python generate.py --no-r --metadata-only --set patch.substance_channel=true patch.crop_channels=true \
    tracks.crop_channels=true patch.substance_map.use=region --out <dir>      # + merge crop_fp_mean_* into metadata.csv
Rscript learn/fit_stan_hier.R cv=learn/outputs_cv_jc-region-2026-12-08 meta=<merged metadata> variant=mindcrops budgets=50,200,0
```

**Next** (replaces the list of section 18; from the review, ordered by expected gain / cost)

1. Horseshoe-type prior on the per-substance deviations (split latent and MIND + per-crop buffers): the per-substance slopes are where both models lose at N = 50.
2. Context encoder that keeps the distance to the nest (pooling in rings around the nest, or radial coordinate channels) and dihedral augmentation (rotations / mirrors of the patch; the movement is isotropic) for the JEPA and the CNN (Scaleway, about 16 jobs).
3. A scenario with a fixed analytical LOD per substance (censoring from 10 to 80 %) and a narrower spread of exposures, closer to field data, to test whether the ranking of the models holds.
4. A single pre-training with a double target (substance deposit + per-crop footprints, split projector).
5. Substance token with authorised uses in the two-encoder model (left-out-substance test).

## 20. Supply–demand capacity diagnostic (SADL): is the encoder starving the latent?

Sun et al., [*SADL: On the Demand-Supply Geometry of Representation Collapse*](https://arxiv.org/abs/2611.21596) (arXiv:2611.21596v1, Nov. 2026), make a point that applies to any joint-embedding model regularised at its endpoint: **a well-behaved endpoint does not certify the representation that feeds it**. In their JEPA world models a batch-shared component of the encoder output falls in the null space of a BatchNorm projector's Jacobian, so neither the task loss nor the anti-collapse regulariser can reach it; the effective rank of the encoder output stagnates around 15 of 192 while the projector output looks healthy. Their fix (not implemented here) adds a one-sided penalty on the encoder output, active only when its "supply" falls below the "demand" read off the endpoint.

Our training regularises `s_hat = P_phi(E_theta(x))` with VICReg variance and covariance (section 1), and we report the effective rank of `s_hat` only. Whether `E_theta` itself carries enough variation was never checked. The two normalised capacity measures of the paper answer that, and they are cheap, so they are now logged without changing the objective:

- `excitation(U)` — normalised coding rate `log det(I + gamma Sigma_U / e_U) / (m log(1 + gamma d / m))`, in [0, 1]: 1 for an isotropic covariance on its full rank `m = min(d, N - 1)`, → 0 at collapse. Invariant to rotation and to global rescaling.
- `transmission(H, Z)` — mean normalised canonical correlation between `H` and `Z` through the ridge-whitened cross-covariance, in [0, 1]: how much of the variation of `H` reaches `Z`.

Both are in `learn/jepa/losses.py` (`gamma = 9`, `rho = 1e-3`, defaults of the paper), written in torch so they keep the autograd graph if the penalty is ever added. `ContextEncoder.features()` exposes the pre-head representation; `embed_stages()` reads the whole chain in the forward pass that was already being made, so the diagnostic costs nothing measurable. Stages: `f` (48 d, pooled CNN features ⊕ tabular branch) → `s_x = E_theta(x)` (8 d) → `s_hat = P_phi(s_x)` (8 d, the endpoint VICReg acts on). Logged per epoch under `val_capacity` and on the test block under `test_capacity`; `run_cv.py` keeps the last epoch's values per fold.

Sanity checks on synthetic matrices (N = 300, d = 8): excitation 0.99 isotropic, 0.23 rank-1, unchanged by a ×100 rescaling; transmission 0.999 for a rotation and for a ×10 scaling, 0.09 for independent draws.

**Result** — `jc-region-2026-12-08`, 3 seeds, 15 epochs, validation block, last epoch:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| excitation `f` (48 d) | 0.189 | 0.170 | 0.170 |
| excitation `s_x` (8 d) | 0.486 | 0.485 | 0.417 |
| excitation `s_hat` (8 d) | 0.516 | 0.528 | 0.498 |
| excitation `s_y` (8 d) | 0.531 | 0.524 | 0.500 |
| transmission `f` → `s_x` | 0.753 | 0.710 | 0.702 |
| transmission `s_x` → `s_hat` | 0.594 | 0.600 | 0.593 |
| effective rank `s_hat` (test) | 3.86 | 3.95 | 4.09 |

- **No trace of the pathology.** Its signature is a representation that stagnates while the endpoint improves. Here every capacity rises monotonically together over the 15 epochs (seed 0: excitation of `s_hat` 0.31 → 0.52, of `f` 0.11 → 0.19, transmission `f` → `s_x` 0.56 → 0.75), on all three seeds. This is the paper's own "healthy baseline" case, where it reports gains within seed noise.
- **The latent uses about half its dimensions, and the encoder is not the reason.** The effective rank of `s_hat` is 3.9 of 8, but the effective rank of `f` is 8.0 of 48 — the encoder supplies more directions than the latent spends. The bottleneck is in the head and the predictor, not upstream. The pre-head layer holds no reserve beyond the width of the bottleneck, which is what end-to-end training should produce.
- **A penalty would be nearly silent here.** With the right pairing — `H = s_x`, same width as the endpoint — supply is `min(0.486, 0.594) = 0.486` against a demand of about 0.52, so the supply term would be `[log(0.52/0.486)]_+^2 ≈ 0.004`, i.e. `4e-5` once weighted (λ_S = 0.01), against loss terms of order 0.03 to 1.
- **Do not pair `H = f`.** With `d_H = 48 >> d_Z = 8` the normalisation of the excitation is structurally low (0.17), the penalty would fire hard and push a 48-wide layer towards isotropy, which nothing here argues for. The paper works at comparable widths (192 → 192) and does not cover this case.

Two limits of the measures themselves, both visible in the synthetic checks: transmission is **second order only** (0.13 on a deterministic quadratic map, 0.74 on `Z = H + noise`), so the 0.59 from `s_x` to the non-linear `P_phi` is a floor, not an established loss; and excitation divides by the **uncentered** energy, so a large batch-shared offset crushes it while the effective rank is untouched (0.002 vs 7.97 on a synthetic example). The two readings are complementary, not redundant.

Conclusion: the supply penalty is not warranted on this model as it stands. The diagnostic is kept — it is free, and it turns "the latent is half idle" into a question with an address.

```bash
.venv/bin/python learn/train_jepa.py --data data/jc-region-2026-12-08 --seeds 0 1 2 \
    --epochs 15 --skip-supervised --out <dir>    # capacities in the log and in jepa_metrics.json
```
