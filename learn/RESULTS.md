# Results — JEPA → censored GLM (Stan), compared with MIND and the supervised CNN

Synthetic data v0.2 (2,000 individuals, 8 spatial blocks). Block split: train = blocks 0–5 (1,500), validation = block 6, **test = block 7 (250 individuals, 15 % censored)**.
The Stan GLM is fitted on **200 individuals** drawn from the training blocks (24 % censored). Backend: rstan 2.32.7, with the same `glm_censored.stan` as for cmdstanr.
Convention checked: `lod` is on the natural scale (0.49–725); on censored rows, `log_conc_obs = log(lod)` (max difference 7.7e-09).

Commands:

```bash
.venv/bin/python learn/train_jepa.py                    # 446 s (3 seeds, 4 threads)
Rscript learn/fit_stan_glm.R                            # 1.6 min, compilation included
# ablation: target view without internal concentrations
.venv/bin/python learn/train_jepa.py --out learn/outputs_ablation --skip-supervised --no-control \
    --drop-target-channels c_central c_hair             # 215 s
Rscript learn/fit_stan_glm.R out=learn/outputs_ablation
```

## 1. MCMC diagnostics

They are good for every fit, in both series: max R̂ ≤ 1.01, min bulk ESS ≥ 880, min tail ESS ≥ 980, **0 divergences**, 4 to 6 s per fit (4 chains × 500 post-warmup iterations).

## 2. Main series (full target view, `--cov-weight 10`)

Metrics are computed on the test block against `log_conc_true`, unless stated otherwise.

| Model | RMSE | Spearman | 90 % cov. (obs., censored) | 90 % cov. (true) | mean lpd |
|---|---|---|---|---|---|
| Stan: chemistry + sex only | 3.16 | 0.439 | 1.000 | 1.000 | −2.39 |
| Stan: MIND (12 buffers) + chemistry | 2.36 | 0.698 | 0.964 | 0.936 | −2.14 |
| Stan: JEPA ŝ (seed 0) + chemistry | 2.20 | 0.786 | 0.960 | 0.956 | −2.06 |
| Stan: JEPA ŝ (seed 1) + chemistry | 2.32 | 0.725 | 0.952 | 0.932 | −2.10 |
| Stan: JEPA ŝ (seed 2) + chemistry | 2.28 | 0.790 | 0.956 | 0.944 | −2.07 |
| Supervised CNN, Tobit (seed 0), 1,500 individuals | 1.90 | 0.755 | 0.964 | 0.944 | −1.90 |
| Supervised CNN, Tobit (seed 1) | 2.13 | 0.776 | 0.972 | 0.944 | −2.05 |
| Supervised CNN, Tobit (seed 2) | 1.80 | 0.814 | 0.964 | 0.956 | −1.90 |
| Control: CNN on `log_conc_true` (MSE) | 1.89 | 0.790 | — | — | — |

Averaged over seeds, JEPA-Stan reaches an RMSE of 2.27, a Spearman of 0.767 and an lpd of −2.08. It beats MIND for **each** of the three seeds.

JEPA diagnostics on the test block:
- effective rank of ŝ: 4.39, 4.92 and 4.63 out of 8;
- linear probe ŝ + chemistry: Spearman 0.763, 0.695 and 0.771;
- probe on s_y, the privileged trajectory encoding: about 0.93–0.95.

Predictive intervals are **conservative**: coverage ranges from 0.95 to 1.0 for a nominal level of 0.90.

## 3. Ablation: target view without `c_central` and `c_hair`

| Model | RMSE | Spearman | 90 % cov. (obs.) | 90 % cov. (true) | mean lpd |
|---|---|---|---|---|---|
| Stan: JEPA ŝ (seed 0) + chemistry | 2.27 | 0.747 | 0.912 | 0.912 | −2.04 |
| Stan: JEPA ŝ (seed 1) + chemistry | 3.08 | 0.495 | 1.000 | 1.000 | −2.38 |
| Stan: JEPA ŝ (seed 2) + chemistry | 2.38 | 0.726 | 0.956 | 0.940 | −2.12 |

References are unchanged: chemistry only 3.16 / 0.439; MIND 2.36 / 0.698.
In the ablation:
- effective rank: 4.36, 3.43 and 4.35;
- probes (Spearman): 0.738, 0.429 and 0.702.

## 4. Interpretation

1. **The chain works end to end.** The ŝ of the frozen encoder are computed from the context alone (patch and chemistry), so they are available at test time. They enter a censored Bayesian GLM that converges cleanly, and censoring is handled consistently in the likelihood, the coverage and the lpd.
2. **A large part of the JEPA gain comes from privileged channels.** In the main series the target view contains `c_hair(t)`, whose final value *is* the uncensored label. The "self-supervised" pre-training has therefore indirectly seen the labels of the 1,500 training individuals. Without these channels, JEPA-Stan falls back on average to the level of MIND (mean Spearman ≈ 0.66 versus 0.70) and becomes seed-dependent: seed 1 drops almost to the level of the chemistry-only model.
   **Honest conclusion: in this prototype, nothing shows that JEPA learns exposure from movement alone better than MIND buffers.**
3. **The supervised CNN stays ahead**, but it used 1,500 labelled individuals, against 200 for Stan. The fair comparison at equal label budget (Tobit CNN on the same 200 individuals) remains to be done.
4. **Partial collapse.** With a covariance weight of 1, the effective rank was 2.4–2.7 out of 8. We chose 10 with a label-free rule: the highest validation rank such that the minimum variance stays ≥ 0.3. **Transparency**: the test probe was also looked at during this tuning (on seed 0, weights 1, 10 and 25). The JEPA figure of the main series is therefore slightly optimistic.
5. **Statistical uncertainty.** There is a single test block of 250 individuals and three seeds. Spearman differences of 0.05 between MIND and JEPA are of the same order as the seed-to-seed variability. Block-wise cross-validation (8 folds) is needed before drawing conclusions.

## 5. Extent limitation: 128 m patch versus 500 m buffers

The patch (128 × 128 px at 1 m) covers ±64 m around the nest. MIND buffers reach **500 m**. The two representations therefore do not see the same landscape:
- JEPA does not see the distant context (treated fields at 100–500 m, organic/conventional ratio of the neighbourhood);
- MIND does not see the fine structure (2–4 m hedges, field edges, exact position of the nest relative to field boundaries).

A performance gap thus mixes the effect of the *method* and that of the *spatial extent*. Ways to separate them:
- add a second, multi-scale patch, for example 512 m at 4 m/px;
- or restrict MIND to the 20 and 100 m buffers to compare at equal extent.

## 6. Suggested next steps

- Block-wise cross-validation (leave-one-block-out) for MIND, JEPA (with and without privileged channels) and the CNN.
- An "honest" target view by default: movement, habitat and external deposit only. Internal concentrations serve as a positive control.
- Supervised CNN at equal label budget (200 individuals).
- Multi-scale patch (§ 5).
- Switch to cmdstanr/CmdStan when disk space allows (no code change).
