#!/usr/bin/env python3
"""JEPA seed robustness: per-seed heads, a selection rule fixed in advance, a
seed ensemble and a non-linear head, on the block CV of run_cv.py.

    .venv/bin/python learn/run_cv.py --variants honest --seeds 0 1 2 3 4 5 --no-cnn \\
        --out learn/outputs_cv_seeds
    .venv/bin/python learn/eval_seeds.py --cv learn/outputs_cv_seeds

Heads, fitted on the frozen s_hat (+ chemistry and sex) of the N labelled
individuals of each fold (same nested subsets as fit_stan_cv.R and the CNN):
- linear   Tobit MAP with the priors of stan/glm_censored.stan (the posterior
           mean of the Stan GLM is close to it; MCMC is not repeated here);
- mlp      Tobit MLP (one hidden layer of 16, weight decay), 80/20 early
           stopping inside the N labels, mean of 5 restarts;
- inter    (--inter) linear Tobit MAP with one slope per substance: features
           x [1, one-hot substance], i.e. a substance intercept and, for every
           feature, the deviation of each substance's slope from the common slope,
           with prior SD --tau x the SD of the main slopes (shrinkage towards a
           common slope). This is the smallest head that can express "this
           feature matters for that substance only".
Representations:
- jepa_s<k>       each seed;
- jepa_selected   the seed with the largest effective rank of s_hat on the
                  VALIDATION block at the end of pre-training (no label used;
                  rule fixed before looking at these results);
- jepa_ensemble   mean of the per-seed predictions (latents of different
                  seeds are not aligned: predictions are averaged, not s_hat);
- jepa_concat     s_hat of all seeds side by side;
- mind            the 12 MIND buffers (reference, same heads).
Every JEPA variant found in jepa_embeddings.csv is evaluated: "honest" under the
names above, another variant v as jepa<v>_* (e.g. jepacrops_ensemble).
Already-predicted models (no head): cnn (cnn_predictions.csv) and the fine-tuned
JEPA, ft_<variant> (ft_predictions.csv), when the files exist.
Outputs in --cv: seeds_results.csv (fold x model x head x N), seeds_summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jepa.data import read_meta  # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cv", default=str(HERE / "outputs_cv_seeds"))
    p.add_argument("--meta", default=str(HERE.parent / "data" / "metadata.csv"))
    p.add_argument("--budgets", type=int, nargs="+", default=[50, 100, 200, 400, 800, 0])
    p.add_argument("--no-mlp", action="store_true")
    p.add_argument("--inter", action="store_true", help="add the per-substance slope head")
    p.add_argument("--tau", type=float, default=0.5, help="prior SD of slope deviations / SD of main slopes")
    p.add_argument("--no-concat", action="store_true", help="skip the concatenation of seeds")
    p.add_argument("--restarts", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


# ----------------------------------------------------------------- heads
def stdz(X, rows):
    m, s = X[rows].mean(0), X[rows].std(0)
    keep = s > 1e-12
    return (X[:, keep] - m[keep]) / s[keep]


def tobit_linear(X, y, cens, llod, tr, X_dev=None, tau=0.5):
    """MAP of glm_censored.stan; returns (mu for all rows, sigma). X_dev: extra
    columns (not re-standardised) with prior SD tau x y_scale instead of y_scale."""
    Xs = stdz(X, tr)
    k_main = Xs.shape[1]
    if X_dev is not None:
        Xs = np.column_stack([Xs, X_dev])
    A, yt, ct, lt = Xs[tr], y[tr], cens[tr], llod[tr]
    k = A.shape[1]
    y_loc, y_scale = yt.mean(), yt.std(ddof=1)
    psd = np.r_[np.full(k_main, y_scale), np.full(k - k_main, tau * y_scale)]

    def nlp(th):
        a, b, ls = th[0], th[1:k + 1], th[k + 1]
        s = np.exp(ls)
        mu = a + A @ b
        ll = np.where(ct, norm.logcdf((lt - mu) / s), norm.logpdf(yt, mu, s))
        lp = norm.logpdf(a, y_loc, 2 * y_scale) + norm.logpdf(b, 0, psd).sum() - s / y_scale + ls
        return -(ll.sum() + lp)

    def grad(th):
        a, b, ls = th[0], th[1:k + 1], th[k + 1]
        s = np.exp(ls)
        mu = a + A @ b
        z = (lt - mu) / s
        # d log-lik / d mu and / d log sigma
        mills = np.exp(np.minimum(norm.logpdf(z) - norm.logcdf(z), 50.0))
        r_ = (yt - mu) / s
        dmu = np.where(ct, -mills / s, r_ / s)
        dls = np.where(ct, -mills * z, r_ ** 2 - 1)
        g_a = dmu.sum() - (a - y_loc) / (2 * y_scale) ** 2
        g_b = A.T @ dmu - b / psd ** 2
        g_ls = dls.sum() - s / y_scale + 1
        return -np.r_[g_a, g_b, g_ls]

    r = minimize(nlp, np.r_[y_loc, np.zeros(k), np.log(y_scale)], jac=grad, method="L-BFGS-B")
    return r.x[0] + Xs @ r.x[1:k + 1], float(np.exp(r.x[k + 1]))


def tobit_nll_t(mu, ls, y, c, l):
    s = torch.exp(ls)
    d = torch.distributions.Normal(mu, s)
    return -torch.where(c, torch.special.log_ndtr((l - mu) / s), d.log_prob(y)).mean()


def tobit_mlp(X, y, cens, llod, tr, seed, restarts=5, epochs=400):
    """Tobit MLP, 80/20 early stopping inside tr; mean over restarts."""
    Xs = stdz(X, tr).astype(np.float32)
    rng = np.random.default_rng(seed)
    sh = rng.permutation(tr)
    n_va = max(10, int(round(0.2 * len(tr))))
    va, fi = sh[:n_va], sh[n_va:]
    T = lambda a: torch.from_numpy(np.asarray(a))          # noqa: E731
    Xt = T(Xs)
    yt, ct, lt = T(y.astype(np.float32)), T(cens), T(llod.astype(np.float32))
    ym, ysd = float(y[fi].mean()), float(y[fi].std() + 1e-6)
    preds, sigmas = [], []
    for r in range(restarts):
        torch.manual_seed(seed * 100 + r)
        net = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
        ls = torch.nn.Parameter(torch.tensor(float(np.log(ysd))))
        opt = torch.optim.AdamW(list(net.parameters()) + [ls], lr=1e-2, weight_decay=1e-2)
        best, state = np.inf, None
        f = lambda idx: ym + ysd * net(Xt[idx]).squeeze(1)   # noqa: E731
        for ep in range(epochs):
            net.train()
            opt.zero_grad()
            loss = tobit_nll_t(f(fi), ls, yt[fi], ct[fi], lt[fi])
            loss.backward()
            opt.step()
            with torch.no_grad():
                v = float(tobit_nll_t(f(va), ls, yt[va], ct[va], lt[va]))
            if v < best - 1e-5:
                best, state, wait = v, ({k: t.clone() for k, t in net.state_dict().items()}, ls.item()), 0
            else:
                wait += 1
                if wait > 40:
                    break
        net.load_state_dict(state[0])
        with torch.no_grad():
            preds.append((ym + ysd * net(Xt).squeeze(1)).numpy())
        sigmas.append(np.exp(state[1]))
    return mix(preds, sigmas)


def mix(mus, sigmas):
    """Gaussian moment match of an equal-weight mixture: mean of the means, and
    variance = mean within-member variance + variance of the member means."""
    mus, sigmas = np.asarray(mus), np.asarray(sigmas, float)
    return mus.mean(0), np.sqrt((sigmas ** 2).mean() + mus.var(0))


# ----------------------------------------------------------------- scores
def score(m, test, mu, sigma):
    yt, yo = m["log_conc_true"][test], m["log_conc_obs"][test]
    ct, ll = m["is_censored"][test].astype(bool), np.log(m["lod"][test])
    sub = m["substance"][test]
    w, acc = 0, 0.0
    for s in np.unique(sub):
        j = sub == s
        if j.sum() > 5:
            acc += j.sum() * spearmanr(mu[j], yt[j])[0]
            w += j.sum()
    lpd = np.where(ct, norm.logcdf(ll, mu, sigma), norm.logpdf(yo, mu, sigma))
    lo, hi = norm.ppf(0.05, mu, sigma), norm.ppf(0.95, mu, sigma)
    return {"rmse_true": float(np.sqrt(np.mean((mu - yt) ** 2))),
            "spearman_true": float(spearmanr(mu, yt)[0]),
            "spearman_within_substance": acc / w,
            "coverage90_true": float(np.mean((lo <= yt) & (yt <= hi))),
            "lpd_mean": float(lpd.mean())}


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    m = read_meta(a.meta)
    n = len(m["id"])
    row = {int(i): r for r, i in enumerate(m["id"].astype(int))}
    y, cens, llod = m["log_conc_obs"], m["is_censored"].astype(bool), np.log(m["lod"])
    chem = np.column_stack([m["logKow"], m["logKoa"], np.log(m["DT50_days"]), (m["sex"] == "M").astype(float)])
    buf = sorted(k for k in m if k.split("_")[0] in ("habitat", "hedge", "ppp", "organic")
                 and not k.startswith("ppp_sub"))
    mind = np.column_stack([np.log1p(m[k]) if not k.startswith("organic") else m[k] for k in buf])
    sub_names = np.unique(m["substance"])
    onehot = (m["substance"][:, None] == sub_names[None, :]).astype(float)
    heads = ["linear"] + (["inter"] if a.inter else []) + ([] if a.no_mlp else ["mlp"])
    rows = []
    root = Path(a.cv)

    def read_pred(path, key):
        out = {}
        if path.exists():
            with open(path) as fh:
                for r in csv.DictReader(fh):
                    out.setdefault((r.get("variant", ""), int(r["n_labels"])), []).append(r)
        return out

    for fd in sorted(root.glob("fold_*")):
        if not (fd / "done.json").exists():
            continue
        info = json.loads((fd / "done.json").read_text())
        k = info["fold"]
        test = np.flatnonzero(m["block"].astype(int) == k)
        with open(fd / "label_subsets.csv") as fh:
            perm = [row[int(r["id"])] for r in sorted(csv.DictReader(fh), key=lambda r: int(r["rank"]))]
        perm = np.array(perm)
        emb = {}                                    # variant -> seed -> (n, d)
        with open(fd / "jepa_embeddings.csv") as fh:
            for r in csv.DictReader(fh):
                v, s_ = r["variant"], int(r["seed"])
                d = sum(1 for c in r if c.startswith("shat_"))
                e = emb.setdefault(v, {}).setdefault(s_, np.full((n, d), np.nan))
                e[row[int(r["id"])]] = [float(r[f"shat_{q + 1}"]) for q in range(d)]
        sel = {}
        for v, ev in emb.items():
            seeds = sorted(ev)
            rank_val = {s_: info["jepa"][f"{v}_seed{s_}"]["last_val_eff_rank"] for s_ in seeds}
            sel[v] = max(seeds, key=lambda s_: rank_val[s_])
            print(f"fold {k} {v}: seeds {seeds}, val eff. rank "
                  + ", ".join(f"{s_}:{rank_val[s_]:.2f}" for s_ in seeds) + f" -> selected {sel[v]}", flush=True)
        given = {("cnn", nl): g for (_, nl), g in read_pred(fd / "cnn_predictions.csv", "").items()}
        given.update({(f"ft_{v}", nl): g for (v, nl), g in read_pred(fd / "ft_predictions.csv", "").items()})
        for N in a.budgets:
            nl = len(perm) if N <= 0 or N >= len(perm) else N
            tr = np.sort(perm[:nl])
            for h in heads:
                def fit(X, n_z=None):
                    if h == "linear":
                        return tobit_linear(X, y, cens, llod, tr)
                    if h == "inter":
                        Xs = stdz(X[:, :n_z], tr)
                        dev = np.column_stack([onehot] + [Xs * onehot[:, [j]] for j in range(onehot.shape[1])])
                        return tobit_linear(X, y, cens, llod, tr, X_dev=dev, tau=a.tau)
                    return tobit_mlp(X, y, cens, llod, tr, seed=k * 1000 + nl, restarts=a.restarts)
                res = {}
                for v, ev in emb.items():
                    pre = "jepa" if v == "honest" else f"jepa{v}"
                    seeds = sorted(ev)
                    per = {s_: fit(np.column_stack([ev[s_], chem]), n_z=ev[s_].shape[1]) for s_ in seeds}
                    res.update({f"{pre}_s{s_}": per[s_] for s_ in seeds})
                    res[f"{pre}_selected"] = per[sel[v]]
                    res[f"{pre}_ensemble"] = mix([per[s_][0] for s_ in seeds], [per[s_][1] for s_ in seeds])
                    if not a.no_concat and h != "inter":
                        res[f"{pre}_concat"] = fit(np.column_stack([ev[s_] for s_ in seeds] + [chem]))
                res["mind"] = fit(np.column_stack([mind, chem]), n_z=mind.shape[1])
                res["chem"] = fit(chem)
                for name, (mu, sg) in res.items():
                    rows.append({"fold": k, "model": name, "head": h, "n_labels": nl,
                                 "selected_seed": sel.get("honest", "") if name == "jepa_selected" else "",
                                 **score(m, test, mu[test], sg[test] if np.ndim(sg) else sg)})
                print(f"  N={nl:4d} {h:6s} within-substance: " + "  ".join(
                    f"{r_['model']} {r_['spearman_within_substance']:.3f}" for r_ in rows[-len(res):]
                    if r_["model"].endswith(("_selected", "_ensemble")) or r_["model"] == "mind"), flush=True)
            for (name, nl_), g in given.items():
                if nl_ != nl:
                    continue
                mu = np.full(n, np.nan)
                for r in g:
                    mu[row[int(r["id"])]] = float(r["pred"])
                rows.append({"fold": k, "model": name, "head": "own", "n_labels": nl, "selected_seed": "",
                             **score(m, test, mu[test], float(g[0]["sigma"]))})
                print(f"  N={nl:4d} own    {name} {rows[-1]['spearman_within_substance']:.3f}", flush=True)
    with open(root / "seeds_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mets = ["rmse_true", "spearman_true", "spearman_within_substance", "coverage90_true", "lpd_mean"]
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["head"], r["n_labels"]), []).append(r)
    summ = []
    for (mo, h, nl), g in sorted(groups.items(), key=lambda t: (t[0][1], t[0][0], t[0][2])):
        out = {"model": mo, "head": h, "n_labels": nl, "n_folds": len(g)}
        for me in mets:
            v = np.array([r[me] for r in g])
            out[f"{me}_mean"], out[f"{me}_sd"] = round(float(v.mean()), 4), round(float(v.std(ddof=1)) if len(v) > 1 else 0, 4)
        summ.append(out)
    with open(root / "seeds_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    print(f"-> {root / 'seeds_results.csv'}, {root / 'seeds_summary.csv'}")


if __name__ == "__main__":
    main()
