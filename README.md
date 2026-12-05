# expo-impregnation-jepa

Prototype codebase linking spatial movement and toxicokinetic simulations to latent-space representation learning (JEPA) and Bayesian censored regression, to predict internal contaminant burden in hair of small mammals.

The repository is a reproducible methodological prototype. It combines a simplified wood mouse (*Apodemus sylvaticus*) movement model derived from MULOT (Qonfluens, manuscript in preparation), a linear toxicokinetic model with a one-way hair compartment following [rPBK](https://github.com/Qonfluens/rPBK) conventions, a JEPA linking landscape patches to trajectories, and a left-censored Bayesian regression in Stan. It is meant to test modelling choices, baselines and uncertainty quantification, not to serve as a production or regulatory tool.

All data are simulated (synthetic landscapes and substances).

Logbook and figures: [qonfluens.github.io/expo-impregnation-jepa](https://qonfluens.github.io/expo-impregnation-jepa/) (sources in `docs/`).

## Repository structure

- `generate.py` generates synthetic landscape blocks, nightly trajectories, external exposure series, PBK internal and hair concentrations (left-censored at the LOD), raster patches around each nest (128 m at 1 m, and 512 m at 8 m), and fixed-radius buffer summaries.
- `impregnation/` holds the simulation modules: `landscape.py`, `movement.py`, `twilight.py`, `engine.py`, `pbk.py`, `substances.py`, `features.py`, `farms.py` (farms, municipalities, sales records and their downscaling), `mulot_io.py`, `backends.py`.
- `config/default.json` sets the default simulation and feature-extraction parameters (including the optional substance map, farms, hair panel and second species, all off by default); `config/design_oat.json` defines the simulation design.
- `learn/` contains the training and evaluation pipeline: `run_cv.py` and `train_jepa.py`, `jepa/`, `stan/glm_censored.stan`, `fit_stan_cv.R` and `fit_stan_glm.R`, `eval_seeds.py`, and the two-encoder model `two_encoders.py`, with results and the benchmark in `RESULTS.md` and diagrams of every model in `MODELS.md`.
- `scaleway/` runs one CV fold per Scaleway Serverless Job (`setup.sh`, `submit.sh`, `fetch.sh`).
- `R/` provides optional bridges: `pbk_rpbk.R` cross-checks the PBK against rPBK, `export_spacemodR_layers.R` exports real landscape layers.
- `tools/` gathers helpers: `check_outputs.py` compares movement with published wood mouse data, `mulot_site_to_block.py` converts a MULOT/GAMA site, `run_design.py` runs the simulation design, `make_site_figures.py` builds the logbook figures.

## Quick start

Python dependencies are `numpy` and `scipy` (`requirements.txt`); the learning step also needs PyTorch (CPU) and R with `rstan` or `cmdstanr`.

### 1. Generate synthetic data

```bash
python3 generate.py              # 8 blocks x 250 individuals, 30 nights
python3 tools/check_outputs.py   # sanity checks and comparison with the literature
```

For quick local iterations:

```bash
python3 generate.py --n-per-block 50 --nights 10 --out data/small
python3 generate.py --no-r       # without R (identical outputs)
```

### 2. Train JEPA and baselines, then fit the censored GLM

```bash
.venv/bin/python learn/run_cv.py     # leave-one-block-out CV: JEPA variants + CNN at equal label budgets
Rscript learn/fit_stan_cv.R          # censored Bayesian GLMs on every fold and budget
```

A single split is quicker: `learn/train_jepa.py`, then `Rscript learn/fit_stan_glm.R out=learn/outputs`. The JEPA target view leaves out internal concentrations by default (`--privileged-targets` restores them as a positive control).

### 3. Simulation design

```bash
.venv/bin/python tools/run_design.py   # one-at-a-time scenarios (TK, noise, censoring, deposit map), metadata only
```

Any config value can be changed from the command line: `generate.py --set pbk.iiv_sd=0.5 measurement.censor_target=0.5`.

[`learn/RESULTS.md`](learn/RESULTS.md) reports the cross-validated results, label-budget curves, controls, the simulation design and a critique of the prototype.

## Connecting external tools

- **MULOT / GAMA trajectories.** Convert a site with `tools/mulot_site_to_block.py`, then replay exported trajectories with `generate.py --external-blocks ... --mulot-trajectories ...`.
- **rPBK and spacemodR.** When installed, `generate.py` cross-checks PBK outputs through `R/pbk_rpbk.R`, and `R/export_spacemodR_layers.R` exports spatial layers for external blocks.

Sibling tools are optional: they are looked up through `RPBK_PATH`, `SPACEMODR_PATH` and `MULOT_PATH`, then next to the repository; otherwise the prototype uses its own equivalents.

## Scope and caveats

- **Simulated benchmark.** Default runs use synthetic landscapes, synthetic chemical properties and application schedules, and simplified movement (no nest relocation, no refuge for males).
- **Spatial scale mismatch.** The 1 m raster patch (128 × 128 px around the nest) captures fine structure, whereas buffers extend to 500 m; method comparisons mix the effect of the method and of the spatial extent.
- **Second species.** The optional second species (*Crocidura russula*) is the wood mouse model with scaled movement, intake and toxicokinetic parameters; the factors are illustrative, not calibrated.
- **Next steps.** See [NEXT.md](NEXT.md) and section 14 of [learn/RESULTS.md](learn/RESULTS.md).

## License

See [LICENSE](LICENSE).
