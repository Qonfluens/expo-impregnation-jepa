# Next session

Short list, in priority order. Details and the full roadmap: section 14 of [learn/RESULTS.md](learn/RESULTS.md). State of the results: the benchmark at the top of RESULTS.md and section 13 (two-encoder model, second species).

0. **JEPA and baselines, after sections 15–19 of RESULTS.md.** Section 19: code review and corrections (MAP seed ensembles, default target view, stable censored likelihood); a GLM with per-crop footprint buffers and per-substance slopes (`fit_stan_hier.R variant=mindcrops`) nearly matches the JEPA from N = 200 (0.82 vs 0.83 under regional use): the JEPA's own contribution is at N = 50 (0.67 vs 0.56; 0.83 vs 0.63 with an exact calendar). Next: horseshoe prior on the per-substance deviations; context encoder keeping the distance to the nest + dihedral augmentation; fixed analytical LOD and narrower exposure spread; single pre-training with a double target.
1. **Substance token with authorised uses** (`learn/two_encoders.py`). Describe each substance by its chemistry and by the crops it is authorised on (with the number of applications), not by chemistry alone. In the simulator the crop × substance pairing is independent of the chemistry, so the left-out-substance test cannot succeed today (RESULTS 13). Rerun `te-base` and `te-subs12` with `--loso`.
2. **Two-encoder capacity with many substances.** With 12 substances the model plateaus at 0.77 while the CNN reaches 0.86: try a wider latent (`--d 32`), a weaker alignment (`--w-align 0.3`), or the hair encoder as a pre-training stage only.
3. **Species.** Traits instead of a one-hot token; a second species that differs in habitat use or activity rhythm (the current shrew is the wood mouse with scaled parameters); cross-species transfer with a few labels of the target species. Add the species to the JEPA pipeline (`run_cv.py`, `fit_stan_cv.R`).
4. **Scaleway runtime.** Split two-encoder folds into several jobs (budgets / LOSO / cross-species) so they stay under the 8 h limit; rerun fold 6 of the 12-substance scenario if needed.
5. **Sales downscaling, version 2** (RESULTS section 14, item 1): ensemble spread, several years, realistic municipality sizes, farm types.
6. **JEPA**: seed ensemble inside the Stan GLM (crop × substance pairing: done, RESULTS 15).
7. **Figures and site**: two-encoder model in the benchmark figure (logbook entries for sections 8–17: done, 2026-12-09).
8. **Realism**: replay of real MULOT/GAMA tracks and spacemodR landscapes through the same CV; calibration on field data.
