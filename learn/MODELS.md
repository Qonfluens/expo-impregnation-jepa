# How the models work

One diagram per component, drawn in the style of the JEPA papers: data at the bottom, information flowing upwards, encoders as trapezoids (wide on the input side), the training cost at the top. Colours mark the role of each block, not the model. Results are in [RESULTS.md](RESULTS.md). Diagrams: `tools/make_model_diagrams.py`.

![Legend](figures/models/legend.svg)

## 0. Overview

![Overview](figures/models/overview.svg)

## 1. Simulator (truth and observation)

![Simulator](figures/models/simulator.svg)

## 2. MIND GLM (reference model)

![MIND GLM](figures/models/mind.svg)

MIND is a GLM, not a GLMM: fixed effects only (one intercept, one slope per covariate, one residual SD). **MIND + substance buffers** adds the three `ppp_sub_mean_r` covariates (mean of the individual's own substance map in each disc) to X.

## 3. JEPA: self-supervised pre-training, then a head

Pre-training uses no label: the context encoder learns to predict, from what is available in the field, the embedding of the simulated track. Patch channels C: 6 by default, +1 with the substance channel (`patch.substance_channel`), +4 with the crop channels (`patch.crop_channels`, section 15 of RESULTS.md). Target view: 6 channels (honest), 8 with `--privileged-targets`, 10 in the `crops` variant.

![JEPA pre-training](figures/models/jepa_pretraining.svg)

After pre-training the encoder is frozen and `s_hat` becomes a set of 8 covariates:

![Heads on the frozen JEPA features](figures/models/jepa_head.svg)

**Crop-resolved target and per-substance slopes** (RESULTS section 15). Variant `crops`: the target view also holds `crop_fp_<crop>`, the drift footprint of each crop along the track (substance-blind). Head `inter`: the frozen features × [1, one-hot substance], i.e. one slope per substance and feature, shrunk towards the common slope. Fine-tuning (`--finetune`): the selected seed's context encoder initialises the supervised CNN below. The same head as a full Bayesian hierarchical model (a GLMM: the per-substance slopes are random effects around the common slope), with the shrinkage tau estimated per latent dimension: `stan/glm_censored_hier.stan`, `fit_stan_hier.R` (RESULTS section 16).


## 4. Supervised CNN (Tobit)

Same context encoder as the JEPA, trained end to end on the labels only.

![Supervised CNN](figures/models/cnn.svg)

## 5. Oracles (ceilings, not models)

![Oracles](figures/models/oracles.svg)

## 6. From sales records to parcel loads (downscaling, `impregnation/farms.py`)

![Downscaling of sales records](figures/models/downscaling.svg)

## 7. Two-encoder model (`learn/two_encoders.py`)

No PBK step and no simulated track: an input encoder of the landscape and an encoder of the measured hair panel share a latent space; a decoder conditioned on the substance's chemistry predicts the hair concentration of any substance, including one never seen in training.

![Two-encoder model](figures/models/two_encoders.svg)

At test time only the input encoder, the substance token and the decoder are used. Ablation: the same input encoder and decoder trained on the prediction loss only ("multi-output CNN"). With several species, the species is a one-hot input of the input encoder; `--no-species` hides it, and `--cross-species` trains on one species only (no species input) and predicts the other.

## 8. Evaluation protocol: leave-one-block-out CV

![Block cross-validation](figures/models/cv.svg)
