# learn/ — JEPA (PyTorch, CPU) → censored Bayesian GLM (Stan), compared with MIND and a supervised CNN

Inputs: outputs of `generate.py` in `data/` (`patches.npy [N,6,128,128]` float16, `trajectories.npy [N,T,8]`, `metadata.csv`).

```bash
# from the repository root
.venv/bin/python learn/train_jepa.py          # Part A: 3 seeds, ~7.5 min CPU (4 threads)
Rscript learn/fit_stan_glm.R                  # Part B: censored GLMs, ~2 min (+ compilation the first time)
```

Python environment: `.venv` created with `uv venv` + `uv pip install torch --index-url https://download.pytorch.org/whl/cpu numpy scipy` (CPU only, ~900 MB).
Stan: `fit_stan_glm.R` uses **cmdstanr** if installed, otherwise **rstan**, with the same `stan/glm_censored.stan`.
To install cmdstanr: `install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos"))); cmdstanr::install_cmdstan(cores = 2)`. Allow about 1 GB of disk and 10 min of compilation.

## Split

The split is strictly by `block`: train = blocks 0–5 (1,500 individuals), validation = block 6, test = block 7 (`--test-blocks`, `--val-blocks`).
All normalisations (patch channel means and standard deviations, tabular variables, trajectories) are estimated on the **training set only**.
The Stan GLM is fitted on a subsample of 200 individuals drawn from the training blocks (`n_train=`).

## Dimensions

| Object | Shape |
|---|---|
| Context view x: patch | `[B, 6, 128, 128]` (float16 on disk, float32 per batch, standardised) |
| x: tabular | `[B, 4]`: logKow, logKoa, log DT50, sex. Species is one-hot encoded; it is constant here (a single species) and therefore dropped, but the code keeps it for multi-species data. |
| `E_theta` CNN | Conv2d 6→16 (5×5, stride 2) → 16→32 (3×3, stride 2) → 32→32 (3×3, stride 2), BatchNorm + ReLU, AdaptiveAvgPool → `[B, 32]` |
| `E_theta` tabular MLP | `[B, 4]` → `[B, 16]`; concatenation `[B, 48]` → MLP → **s_x `[B, 8]`** |
| `P_phi` | MLP 8 → 32 → 8: **ŝ_y `[B, 8]`** |
| Target view y | trajectory `[B, 8, 720]` (hourly, 30 days); concentrations and deposit as log1p; standardised |
| `E_y` / `E_ema` | Conv1d 8→32 (kernel = stride = 24 h) → `[B, 32, 30]` → Conv1d k3 → AdaptiveAvgPool1d(4) → `[B, 128]` → MLP → **s_y `[B, 8]`** |

## JEPA objective

```
L = 25 [ |ŝ_y − sg(s_y^ema)|² + |sg(ŝ_y) − s_y^online|² ] + 25 [ var(ŝ_y) + var(s_y^online) ] + 10 [ cov(ŝ_y) + cov(s_y^online) ]
```

The weights are set with `--var-weight` (default 25) and `--cov-weight` (default 10).
With a covariance weight of 1 the space partly collapsed: effective rank about 2.5 out of 8 (see `RESULTS.md`).
`--drop-target-channels c_central c_hair` removes internal concentrations from the target view. These channels are privileged: the final value of `c_hair` is the label.

The two views differ in nature (raster versus time series), so the target encoder cannot be an EMA copy of the context encoder as in I-JEPA. We use an "online" target encoder `E_y`, pulled towards what the context can predict and kept from collapsing by VICReg. Its EMA copy (τ = 0.99, no gradient) provides the targets of the prediction term.

Anti-collapse diagnostics, at each epoch on the validation set: minimum variance per dimension and **effective rank** (exponential of the entropy of the normalised singular values; 8 if the space is used isotropically, 1 if it collapses onto a line).

After training, `E_theta` and `P_phi` are **frozen**. The script exports ŝ_y = P_phi(E_theta(x)), computed from x alone and therefore available at test time, to `outputs/jepa_embeddings.csv` (one row per individual and seed). `jepa_targets_privileged.csv` contains s_y, computed from the trajectories: this is privileged information, never to be used at test time.

## Supervised baseline

It has **the same architecture** (`E_theta` + linear head) and is trained directly on `log_conc_obs` with a **Tobit** likelihood, i.e. left-censored below log(lod). The best epoch is selected on the validation block. A control trained on `log_conc_true` with MSE is run on one seed.

## Censored GLM (Stan)

y_i ~ N(α + X_i β, σ) if the sample is observed; if `is_censored`, the contribution is `normal_lcdf(log(lod_i) | μ_i, σ)`.
Convention checked by the script: `lod` is on the natural scale, and `log_conc_obs` equals `log(lod)` when the sample is censored.

Covariate sets:
- chemistry + sex only (reference);
- **MIND**: 12 buffers + chemistry;
- **JEPA-Stan**: the 8 dimensions of ŝ_y + chemistry, one fit per JEPA seed.

The supervised CNN is scored with the same metrics.

Metrics on the test block:
- RMSE and Spearman correlation of the posterior mean of μ against `log_conc_true`;
- coverage of the 90 % predictive interval, accounting for censoring: a censored sample is covered if the interval extends below log(lod);
- mean log predictive density, censoring included.

MCMC diagnostics: maximum R̂, minimum bulk and tail ESS, divergences.

**Limitation to keep in mind**: the patch covers 128 m, whereas MIND buffers reach 500 m. JEPA does not see the distant landscape context; MIND does not see the fine structure (2–4 m hedges, field edges) around the nest.

Results and interpretation: `RESULTS.md`.
