#!/usr/bin/env python3
"""Simulation design: how much of the hair signal is recoverable, scenario by scenario.

    .venv/bin/python tools/run_design.py                       # config/design_oat.json
    .venv/bin/python tools/run_design.py --only pbk.iiv_sd     # one factor
    .venv/bin/python tools/run_design.py --evaluate-only       # re-score existing scenarios

For every scenario of the design (baseline + one factor changed at a time, x
replicate seeds; optional external scenarios: spacemodR layers, MULOT replay),
generate.py runs with --metadata-only (no patches: ~25 s, ~1 MB) into
data/design/<scenario>/. Each scenario is then scored by leave-one-block-out
cross-validation of a censored (Tobit) Gaussian regression on log_conc_obs,
fitted on a label budget drawn in the training blocks: the same likelihood and
priors as stan/glm_censored.stan, at the posterior mode (MAP) to stay fast.

Covariate sets (each with chemistry + sex, except "substance"):
- substance      substance one-hot + sex: what the substance identity explains;
- chem           logKow, logKoa, log DT50 + sex;
- mind           12 MIND buffers (20/100/500 m) + chem;
- oracle_exp     log of the TRUE mean external exposure + chem (ceiling for any
                 landscape representation that recovers exposure perfectly);
- oracle_exp_tk  + true log ke and log khair (ceiling of the simulation itself:
                 what remains is analytical noise and censoring).
Metrics on the held-out block, against log_conc_true: RMSE, Spearman,
within-substance Spearman, share censored. JEPA is not re-trained here (one
JEPA per scenario costs ~10 min); the design says where it can still gain.

Outputs: learn/outputs_design/design_results.csv (per fold) and design_summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "learn"))
from jepa.data import read_meta  # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", default=str(ROOT / "config" / "design_oat.json"))
    p.add_argument("--data", default=str(ROOT / "data" / "design"))
    p.add_argument("--out", default=str(ROOT / "learn" / "outputs_design"))
    p.add_argument("--only", nargs="+", help="factors to run (default: all)")
    p.add_argument("--evaluate-only", action="store_true", help="do not generate, score existing scenarios")
    p.add_argument("--python", default=sys.executable)
    return p.parse_args()


def scenarios(design, only):
    out = []
    for seed in design["replicate_seeds"]:
        out.append({"name": f"base_s{seed}", "factor": "base", "level": "base", "seed": seed, "set": []})
        for key, f in design["factors"].items():
            if only and key not in only:
                continue
            for lv in f["levels"]:
                out.append({"name": f"{key}={lv}_s{seed}", "factor": key, "level": lv, "seed": seed,
                            "set": [f"{key}={json.dumps(lv)}"]})
    for e in design.get("external", []):
        if e.get("enabled"):
            out.append({"name": e["name"], "factor": "external", "level": e["name"], "seed": design["replicate_seeds"][0],
                        "set": [], "args": e["args"], "prepare": e.get("prepare")})
    return out


# ------------------------------------------------------------------ Tobit MAP
def tobit_map(X, y, cens, log_lod):
    """MAP of glm_censored.stan: alpha ~ N(y_loc, 2 y_scale), beta ~ N(0, y_scale),
    sigma ~ Exp(1 / y_scale); X standardised on the fitting rows."""
    n, k = X.shape
    y_loc, y_scale = y.mean(), y.std(ddof=1)

    def nlp(th):
        a, b, ls = th[0], th[1:k + 1], th[k + 1]
        s = np.exp(ls)
        mu = a + X @ b
        ll = np.where(cens, norm.logcdf((log_lod - mu) / s), norm.logpdf(y, mu, s))
        lp = norm.logpdf(a, y_loc, 2 * y_scale) + norm.logpdf(b, 0, y_scale).sum() - s / y_scale + ls
        return -(ll.sum() + lp)

    th0 = np.r_[y_loc, np.zeros(k), np.log(y_scale)]
    r = minimize(nlp, th0, method="L-BFGS-B")
    return r.x[0], r.x[1:k + 1], float(np.exp(r.x[k + 1]))


def covariates(m):
    sex = (m["sex"] == "M").astype(float)
    chem = np.column_stack([m["logKow"], m["logKoa"], np.log(m["DT50_days"]), sex])
    subs = np.unique(m["substance"])
    subst = np.column_stack([(m["substance"] == s).astype(float) for s in subs[1:]] + [sex])
    bufs = []
    for v in ("habitat_area_m2", "hedge_length_m", "ppp_obs_mean", "organic_ratio"):
        for r in (20, 100, 500):
            x = m[f"{v}_{r}"]
            bufs.append(np.log1p(x) if v != "organic_ratio" else x)
    mind = np.column_stack(bufs)
    ox = np.log(m["ext_exposure_mean"])[:, None]
    tk = np.column_stack([np.log(m["ke_per_h"]), np.log(m["khair_per_h"])])
    return {"substance": subst, "chem": chem, "mind": np.hstack([mind, chem]),
            "oracle_exp": np.hstack([ox, chem]), "oracle_exp_tk": np.hstack([ox, tk, chem])}


def evaluate(data_dir, budget, seed):
    m = read_meta(Path(data_dir) / "metadata.csv")
    block = m["block"].astype(int)
    y, cens = m["log_conc_obs"], m["is_censored"].astype(bool)
    log_lod, y_true, sub = np.log(m["lod"]), m["log_conc_true"], m["substance"]
    covs = covariates(m)
    rows = []
    for k in np.unique(block):
        pool = np.flatnonzero(block != k)
        test = np.flatnonzero(block == k)
        tr = np.sort(np.random.default_rng([seed, int(k)]).permutation(pool)[:budget])
        for name, X in covs.items():
            mu_, sd_ = X[tr].mean(0), X[tr].std(0)
            keep = sd_ > 1e-12
            Z = (X[:, keep] - mu_[keep]) / sd_[keep]
            a, b, s = tobit_map(Z[tr], y[tr], cens[tr], log_lod[tr])
            pr = a + Z[test] @ b
            within = [(spearmanr(pr[sub[test] == u], y_true[test][sub[test] == u]).statistic,
                       (sub[test] == u).sum()) for u in np.unique(sub[test]) if (sub[test] == u).sum() > 5]
            w = np.array([n for _, n in within], float)
            rows.append({"fold": int(k), "model": name, "n_labels": len(tr),
                         "rmse_true": float(np.sqrt(np.mean((pr - y_true[test]) ** 2))),
                         "spearman_true": float(spearmanr(pr, y_true[test]).statistic),
                         "spearman_within_substance": float(np.sum([c for c, _ in within] * w) / w.sum()),
                         "sigma": s, "censored_share": float(cens.mean())})
    return rows


def main():
    a = parse()
    design = json.loads(Path(a.design).read_text())
    budget = int(design.get("label_budget", 200))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for sc in scenarios(design, a.only):
        d = Path(a.data) / sc["name"]
        if not a.evaluate_only and not (d / "metadata.csv").exists():
            if sc.get("prepare"):
                subprocess.run(sc["prepare"], cwd=ROOT, check=True)
            cmd = [a.python, str(ROOT / "generate.py"), "--no-r", "--metadata-only", "--seed", str(sc["seed"]),
                   "--out", str(d)] + (["--set"] + sc["set"] if sc["set"] else []) + sc.get("args", [])
            print(" ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        if not (d / "metadata.csv").exists():
            print(f"  {sc['name']}: no data, skipped")
            continue
        rows = evaluate(d, budget, sc["seed"])
        for r in rows:
            results.append({"scenario": sc["name"], "factor": sc["factor"], "level": sc["level"],
                            "seed": sc["seed"], **r})
        s = {mod: np.mean([r["spearman_within_substance"] for r in rows if r["model"] == mod])
             for mod in ("mind", "oracle_exp", "oracle_exp_tk")}
        print(f"  {sc['name']}: within-substance Spearman  MIND {s['mind']:.3f} | oracle exposure "
              f"{s['oracle_exp']:.3f} | oracle exposure + TK {s['oracle_exp_tk']:.3f}", flush=True)
    if not results:
        sys.exit("no scenario scored")
    with open(out / "design_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    # summary: mean over folds and replicate seeds
    keys = sorted({(r["factor"], str(r["level"]), r["model"]) for r in results})
    summ = []
    for f, lv, mod in keys:
        sel = [r for r in results if r["factor"] == f and str(r["level"]) == lv and r["model"] == mod]
        summ.append({"factor": f, "level": lv, "model": mod, "n": len(sel),
                     **{f"{k}_mean": round(float(np.mean([r[k] for r in sel])), 4)
                        for k in ("rmse_true", "spearman_true", "spearman_within_substance", "censored_share")},
                     "spearman_within_substance_sd": round(float(np.std([r["spearman_within_substance"]
                                                                         for r in sel], ddof=1)), 4)})
    with open(out / "design_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    print(f"-> {out}/design_results.csv, design_summary.csv")


if __name__ == "__main__":
    main()
