#!/usr/bin/env python3
"""Leave-one-block-out cross-validation and label-budget curves (Part A, CV).

    .venv/bin/python learn/run_cv.py                 # 8 folds, ~11 min per fold (4 threads)
    .venv/bin/python learn/run_cv.py --folds 0 1     # some folds only
    Rscript learn/fit_stan_cv.R                      # Part B on every fold and budget

Fold k: test = block k, validation = block k+1 (mod 8; used only for the JEPA
collapse diagnostics, never for labels), training pool = the 6 other blocks.

Per fold:
- label subsets: one random permutation of the training pool; the budget N
  takes its first N individuals, so the subsets are nested (50 < 100 < ... <
  all). The same subsets are used by the Stan GLMs (fit_stan_cv.R) and by the
  supervised CNN: equal label budget.
- JEPA variants, pre-trained on the whole training pool WITHOUT labels:
    honest      target view without c_central / c_hair (seeds --seeds)
    privileged  target view with them: positive control, leaks the labels
    multiscale  honest + 512 m coarse patch in the context encoder
  The frozen s_hat of every individual of the pool and of the test block is saved.
- supervised CNN (Tobit on log_conc_obs), one per budget: trained on 80 % of the
  N labelled individuals, early-stopped on the other 20 % (min 10); the
  validation block is never used, so the CNN sees exactly N labels.

A fold is skipped when its done.json exists (resume after a crash).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from jepa.data import PRIVILEGED_CHANNELS, Prepared   # noqa: E402
from jepa.losses import collapse_diag                  # noqa: E402
from train_jepa import embed, train_jepa, train_supervised  # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(HERE.parent / "data"))
    p.add_argument("--out", default=str(HERE / "outputs_cv"))
    p.add_argument("--folds", type=int, nargs="+", help="test blocks (default: all)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="seeds of the honest JEPA")
    p.add_argument("--budgets", type=int, nargs="+", default=[50, 100, 200, 400, 800, 0],
                   help="label budgets (0 = whole training pool)")
    p.add_argument("--variants", nargs="+", default=["honest", "privileged", "multiscale"])
    p.add_argument("--no-cnn", action="store_true")
    p.add_argument("--target-deposit", choices=["true", "analyst"], default="true",
                   help="deposit channel of the JEPA target view: from the true deposit field, or read "
                        "from the analyst's map along the same tracks (ext_deposit_obs)")
    p.add_argument("--split-seed", type=int, default=20261203)
    # training hyper-parameters (same defaults as train_jepa.py)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--sup-epochs", type=int, default=25)
    p.add_argument("--sup-steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--ema", type=float, default=0.99)
    p.add_argument("--var-weight", type=float, default=25.0)
    p.add_argument("--cov-weight", type=float, default=10.0)
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_fold(a, k, n_blocks, out, log):
    val = (k + 1) % n_blocks
    D = Prepared(a.data, ([k], [val]), log, coarse="multiscale" in a.variants, target_deposit=a.target_deposit)
    pool, test = D.split.train, D.split.test
    ids = D.meta["id"].astype(int)
    rng = np.random.default_rng([a.split_seed, k])
    perm = rng.permutation(pool)
    write_csv(out / "label_subsets.csv",
              [{"fold": k, "id": int(ids[i]), "rank": r} for r, i in enumerate(perm)])
    rows_idx = np.concatenate([pool, test])
    info = {"fold": k, "test_block": k, "val_block": val, "n_pool": len(pool), "n_test": len(test),
            "test_censored": float(D.cens[test].mean()), "jepa": {}, "cnn": {}}

    # ------------------------------------------------------------- JEPA variants
    runs = []
    for v in a.variants:
        runs += [(v, s) for s in (a.seeds if v == "honest" else a.seeds[:1])]
    emb = []
    for v, seed in runs:
        ts = time.perf_counter()
        D.use_coarse = v == "multiscale"
        D.set_target_view(() if v == "privileged" else PRIVILEGED_CHANNELS)
        log(f"  fold {k}: JEPA {v} seed {seed} (target {D.target_channels})")
        enc, pred, ema, hist = train_jepa(D, a, seed, log)
        sh, _ = embed(D, enc, pred, ema, rows_idx)
        diag = collapse_diag(sh[len(pool):])
        info["jepa"][f"{v}_seed{seed}"] = {"test_eff_rank": diag["eff_rank"], "test_min_var": diag["min_var"],
                                          "last_val_eff_rank": hist[-1]["val_eff_rank_shat"],
                                          "seconds": round(time.perf_counter() - ts, 1)}
        for j, i in enumerate(rows_idx):
            emb.append({"fold": k, "variant": v, "seed": seed, "id": int(ids[i]),
                        **{f"shat_{q + 1}": f"{sh[j, q]:.5g}" for q in range(a.d)}})
    D.use_coarse = False
    if emb:
        write_csv(out / "jepa_embeddings.csv", emb)

    # ------------------------------------------------- supervised CNN, label budgets
    if not a.no_cnn:
        pr_rows = []
        for N in a.budgets:
            n_lab = len(pool) if N <= 0 or N >= len(pool) else N
            lab = perm[:n_lab]
            n_va = max(10, int(round(0.2 * n_lab)))
            r2 = np.random.default_rng([a.split_seed, k, n_lab])
            sh_lab = r2.permutation(lab)
            ts = time.perf_counter()
            pr, sigma = train_supervised(D, a, 0, "obs", log, train_idx=sh_lab[n_va:], val_idx=sh_lab[:n_va],
                                         steps=a.sup_steps)
            info["cnn"][str(n_lab)] = {"sigma": sigma, "seconds": round(time.perf_counter() - ts, 1)}
            log(f"  fold {k}: CNN Tobit, {n_lab} labels ({n_lab - n_va} fit + {n_va} early stopping), "
                f"{info['cnn'][str(n_lab)]['seconds']} s")
            for i in test:
                pr_rows.append({"fold": k, "n_labels": n_lab, "seed": 0, "id": int(ids[i]),
                                "pred": f"{pr[i]:.6g}", "sigma": f"{sigma:.6g}"})
        write_csv(out / "cnn_predictions.csv", pr_rows)
    return info


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    meta_blocks = np.loadtxt(Path(a.data) / "metadata.csv", delimiter=",", skiprows=1, usecols=2, dtype=int)
    n_blocks = int(meta_blocks.max()) + 1
    folds = a.folds if a.folds is not None else list(range(n_blocks))
    (root / "cv_args.json").write_text(json.dumps(vars(a), indent=1))
    for k in folds:
        out = root / f"fold_{k}"
        if (out / "done.json").exists():
            print(f"fold {k}: done, skipped")
            continue
        out.mkdir(exist_ok=True)
        lines = []

        def log(s):
            print(s, flush=True)
            lines.append(s)

        t0 = time.perf_counter()
        info = run_fold(a, k, n_blocks, out, log)
        info["seconds"] = round(time.perf_counter() - t0, 1)
        (out / "train.log").write_text("\n".join(lines) + "\n")
        (out / "done.json").write_text(json.dumps(info, indent=1))
        log(f"fold {k} done in {info['seconds']} s")


if __name__ == "__main__":
    main()
