# Next session

Short list, in priority order. Details and the full roadmap: section 14 of [learn/RESULTS.md](learn/RESULTS.md). State of the results: the benchmark at the top of RESULTS.md and section 13 (two-encoder model, second species).

0. **JEPA, after sections 15–17 of RESULTS.md** (crop-resolved target + per-substance slopes in a hierarchical Stan head: calibrated intervals, robust to the prior on tau; the JEPA leads the CNN up to N = 200 under regional use; with an exact map the honest latent with a common slope stays best at small N). Next: a target keeping both the substance deposit and the per-crop footprints (d = 16 or split latent); label-free choice of the target; farm scenarios with the crops target; a regularised prior on tau that selects common vs per-substance slopes.
1. **Substance token with authorised uses** (`learn/two_encoders.py`). Describe each substance by its chemistry and by the crops it is authorised on (with the number of applications), not by chemistry alone. In the simulator the crop × substance pairing is independent of the chemistry, so the left-out-substance test cannot succeed today (RESULTS 13). Rerun `te-base` and `te-subs12` with `--loso`.
2. **Two-encoder capacity with many substances.** With 12 substances the model plateaus at 0.77 while the CNN reaches 0.86: try a wider latent (`--d 32`), a weaker alignment (`--w-align 0.3`), or the hair encoder as a pre-training stage only.
3. **Species.** Traits instead of a one-hot token; a second species that differs in habitat use or activity rhythm (the current shrew is the wood mouse with scaled parameters); cross-species transfer with a few labels of the target species. Add the species to the JEPA pipeline (`run_cv.py`, `fit_stan_cv.R`).
4. **Scaleway runtime.** Split two-encoder folds into several jobs (budgets / LOSO / cross-species) so they stay under the 8 h limit; rerun fold 6 of the 12-substance scenario if needed.
5. **Sales downscaling, version 2** (RESULTS section 14, item 1): ensemble spread, several years, realistic municipality sizes, farm types.
6. **JEPA**: seed ensemble inside the Stan GLM (crop × substance pairing: done, RESULTS 15).
7. **Figures and site**: two-encoder model in the benchmark figure (logbook entries for sections 8–17: done, 2026-12-09).
8. **Realism**: replay of real MULOT/GAMA tracks and spacemodR landscapes through the same CV; calibration on field data.
