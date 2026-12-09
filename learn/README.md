# learn/ — JEPA (PyTorch, CPU) → censored Bayesian GLM (Stan), compared with MIND and a supervised CNN

Inputs: outputs of `generate.py` in `data/` (`patches.npy [N,C,128,128]` and `patches_coarse.npy [N,C,64,64]` float16, C = 6, or 7 with `patch.substance_channel`, `trajectories.npy [N,T,9]`, plus 4 `crop_fp_*` channels with `tracks.crop_channels`, `metadata.csv`).

```bash
# from the repository root
# block-wise cross-validation (main protocol)
.venv/bin/python learn/run_cv.py              # 8 folds x (4 JEPA + 6 CNN), ~12 min per fold (4 threads); resumable
Rscript learn/fit_stan_cv.R                   # censored GLMs on every fold and label budget
Rscript learn/fit_stan_hier.R cv=... meta=... variant=crops   # per-substance slopes, partially pooled (RESULTS 16)
# JEPA seed robustness (6 seeds, selection rule, ensemble, MLP head)
.venv/bin/python learn/run_cv.py --variants honest --seeds 0 1 2 3 4 5 --no-cnn --out learn/outputs_cv_seeds
.venv/bin/python learn/eval_seeds.py --cv learn/outputs_cv_seeds
# two-encoder model (hair panel per individual, crop channels; options --loso, --cross-species, --no-species)
.venv/bin/python generate.py --no-r --set measurement.panel=true patch.crop_channels=true --out data/panel
.venv/bin/python learn/two_encoders.py --data data/panel --loso
# one fold per Scaleway Serverless Job (see scaleway/): bash scaleway/setup.sh; bash scaleway/submit.sh <prefix>
# single split (test block 7), quicker
.venv/bin/python learn/train_jepa.py          # Part A: 3 seeds, ~7.5 min CPU (4 threads)
Rscript learn/fit_stan_glm.R out=learn/outputs  # Part B: censored GLMs, ~2 min (+ compilation the first time)
```

Python environment: `.venv` created with `uv venv` + `uv pip install torch --index-url https://download.pytorch.org/whl/cpu numpy scipy` (CPU only, ~900 MB).
Stan: `fit_stan_glm.R` uses **cmdstanr** if installed, otherwise **rstan**, with the same `stan/glm_censored.stan`.
To install cmdstanr: `install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos"))); cmdstanr::install_cmdstan(cores = 2)`. Allow about 1 GB of disk and 10 min of compilation.

## Split

The split is strictly by `block`: train = blocks 0–5 (1,500 individuals), validation = block 6, test = block 7 (`--test-blocks`, `--val-blocks`).
All normalisations (patch channel means and standard deviations, tabular variables, trajectories) are estimated on the **training set only**.
Cross-validation (`run_cv.py`): fold k tests on block k, uses block k+1 (mod 8) for the JEPA collapse diagnostics only, and the 6 other blocks as training pool.

**Label budget.** JEPA is pre-trained on the whole training pool without labels. Labels enter only through the head: the Stan GLM is fitted on N labelled individuals of the pool (N = 200 by default in `fit_stan_glm.R`, `n_train=`; N = 50, 100, 200, 400, 800 and 1,500 in the CV). In the CV, the supervised CNN is trained on **the same N individuals**, with early stopping on 20 % of them (at least 10); it never sees the labels of the validation block.

## Dimensions

| Object | Shape |
|---|---|
| Context view x: patch | `[B, 6, 128, 128]` (float16 on disk, float32 per batch, standardised) |
| x: coarse patch (`--multiscale`) | `[B, 6, 64, 64]`: 512 m at 8 m/px, the extent of the 500 m buffers; own CNN branch, features concatenated |
| x: tabular | `[B, 4]`: logKow, logKoa, log DT50, sex. Species is one-hot encoded; it is constant here (a single species) and therefore dropped, but the code keeps it for multi-species data. |
| `E_theta` CNN | Conv2d 6→16 (5×5, stride 2) → 16→32 (3×3, stride 2) → 32→32 (3×3, stride 2), BatchNorm + ReLU, AdaptiveAvgPool → `[B, 32]` |
| `E_theta` tabular MLP | `[B, 4]` → `[B, 16]`; concatenation `[B, 48]` → MLP → **s_x `[B, 8]`** |
| `P_phi` | MLP 8 → 32 → 8: **ŝ_y `[B, 8]`** |
| Target view y | trajectory `[B, 6, 720]` (hourly, 30 days): position, habitat, hedge, activity, external deposit (log1p); standardised. `[B, 8, 720]` with `--privileged-targets`; `[B, 10, 720]` in the `crops` variant (4 crop footprints added) |
| `E_y` / `E_ema` | Conv1d C_y→32 (C_y = channels of the target view: 6, 8 or 10) (kernel = stride = 24 h) → `[B, 32, 30]` → Conv1d k3 → AdaptiveAvgPool1d(4) → `[B, 128]` → MLP → **s_y `[B, 8]`** |

## JEPA objective

```
L = 25 [ |ŝ_y − sg(s_y^ema)|² + |sg(ŝ_y) − s_y^online|² ] + 25 [ var(ŝ_y) + var(s_y^online) ] + 10 [ cov(ŝ_y) + cov(s_y^online) ]
```

The weights are set with `--var-weight` (default 25) and `--cov-weight` (default 10).
With a covariance weight of 1 the space partly collapsed: effective rank about 2.5 out of 8 (see `RESULTS.md`).
**Target view and leakage.** By default the target view leaves out the internal concentrations `c_central` and `c_hair`: the final value of `c_hair` is the label, so a target view that contains them leaks the label of every training individual into the pre-training. `--privileged-targets` puts them back, as a positive control only. The remaining channels (movement, habitat, external deposit) are outputs of the movement and exposure simulation, which can be run for any individual without measurement: they are legitimate self-supervised targets.

The two views differ in nature (raster versus time series), so the target encoder cannot be an EMA copy of the context encoder as in I-JEPA. We use an "online" target encoder `E_y`, pulled towards what the context can predict and kept from collapsing by VICReg. Its EMA copy (τ = 0.99, no gradient) provides the targets of the prediction term.

Anti-collapse diagnostics, at each epoch on the validation set: minimum variance per dimension and **effective rank** (exponential of the entropy of the normalised singular values; 8 if the space is used isotropically, 1 if it collapses onto a line).

After training, `E_theta` and `P_phi` are **frozen**. The script exports ŝ_y = P_phi(E_theta(x)), computed from x alone and therefore available at test time, to `outputs/jepa_embeddings.csv` (one row per individual and seed). `jepa_targets_privileged.csv` contains s_y, computed from the trajectories: this is privileged information, never to be used at test time.

## Supervised baseline

It has **the same architecture** (`E_theta` + linear head) and is trained directly on `log_conc_obs` with a **Tobit** likelihood, i.e. left-censored below log(lod). The best epoch is selected on the validation block. A control trained on `log_conc_true` with MSE is run on one seed.

## Censored GLM (Stan)

y_i ~ N(α + X_i β, σ) if the sample is observed; if `is_censored`, the contribution is `normal_lcdf(log(lod_i) | μ_i, σ)`.
Convention checked by the script: `lod` is on the natural scale, and `log_conc_obs` equals `log(lod)` when the sample is censored.

Covariate sets in `fit_stan_glm.R`:
- chemistry + sex only (reference);
- **MIND**: 12 buffers + chemistry;
- **JEPA-Stan**: the 8 dimensions of ŝ_y + chemistry, one fit per JEPA seed.

`fit_stan_cv.R` adds, at N = 200: substance one-hot (what the substance identity explains), MIND restricted to 20 and 100 m (same extent as the 128 m patch), MIND + JEPA, the privileged and multi-scale JEPA, and two **oracles** that use simulated quantities never observable in the field (true mean external exposure; plus true ke and khair). The oracles are ceilings, not competitors.

The supervised CNN is scored with the same metrics.

Metrics on the test block:
- RMSE and Spearman correlation of the posterior mean of μ against `log_conc_true`;
- **within-substance Spearman** (CV only): Spearman computed within each substance, averaged with weights. The pooled Spearman is inflated by differences between substances, which chemistry alone captures; the within-substance one measures what the landscape representation adds;
- mean width of the 90 % predictive interval (CV only);
- coverage of the 90 % predictive interval, accounting for censoring: a censored sample is covered if the interval extends below log(lod);
- mean log predictive density, censoring included.

MCMC diagnostics: maximum R̂, minimum bulk and tail ESS, divergences.

**Extent**: the patch covers 128 m, whereas MIND buffers reach 500 m. JEPA does not see the distant landscape context; MIND does not see the fine structure (2–4 m hedges, field edges) around the nest. The CV compares at equal extent both ways: MIND 20/100 m against the 128 m JEPA, and the multi-scale JEPA (128 m + 512 m) against MIND 20/100/500 m.

## Simulation design

`tools/run_design.py` runs the one-at-a-time design of `config/design_oat.json` (TK variability, elimination rate, hair turnover, analytical noise, censoring, bias of the observed deposit map; two replicate seeds; optional spacemodR or MULOT-replay scenarios). Each scenario is generated with `generate.py --metadata-only --set key=value` and scored by block-wise CV of a censored regression (MAP of the Stan model) at N = 200, for chemistry, MIND and the two oracles. Outputs: `learn/outputs_design/`.

Results and interpretation: `RESULTS.md`.
