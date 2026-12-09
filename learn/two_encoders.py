#!/usr/bin/env python3
"""Two-encoder model without a mechanistic TK step, under block CV.

    python3 generate.py --set measurement.panel=true patch.crop_channels=true --out data/panel
    .venv/bin/python learn/two_encoders.py --data data/panel --out learn/outputs_twoenc

Data: hair_panel.csv (every substance measured on every individual, censored at
a per-substance LOD), patches with substance-blind crop channels (drift
footprint of each crop), substances.csv (chemistry).

Model (diagram in MODELS.md):
- substance embedding e_s = MLP(logKow, logKoa, log DT50): a substance is
  described by its chemistry, so the decoder can be asked about a substance
  never seen in training;
- input encoder  z_in  = E_in(patch, sex, species): landscape context of the
  individual, substance-blind (one latent per individual); the species is a
  one-hot token (absent when the data hold a single species);
- hair encoder   z_out = E_out({(y_s, censored_s, e_s)}): DeepSets over the
  measured panel (per-element MLP, mean pooling), with random masking of
  substances during training;
- decoder        mu_s, sigma_s = Dec(z, e_s): MLP on [z, e_s, z * W e_s]
  (bilinear term: which landscape features matter for which substance);
- loss on labelled individuals:
      Tobit(Dec(z_in, e_s), y_s)                       prediction from the landscape
    + Tobit(Dec(z_out_masked, e_s), y_s)               panel reconstruction (masked)
    + w_align * MSE(z_in, stopgrad(z_out))             the two encoders agree
    + w_var * VICReg variance(z_out)                    no collapse
  At test time only E_in and Dec are used.
- ablation "multi-output CNN": the same E_in and Dec, prediction loss only.
Baseline: per-substance Tobit on the 12 MIND buffers + sex (+ species).

Per fold (test block k, the 6 other blocks except k+1 as pool, as run_cv.py),
label budgets N (individuals with a measured panel, nested subsets, 20 % of
them for early stopping). Option --loso: leave one substance out of the
training panels and predict it on the test block (all budgets = whole pool).
Option --cross-species (several species): train on the labelled pool of one
species only, without species token, and score on every species of the test
block; held_out = "species:<training species>". Per target species, the
transfer score (trained on the other species) sits next to the within-species
score (trained on the same species).
Outputs: fold_k/results.csv (fold, model, N, held_out, substance, species,
metrics; species "all" pools the test individuals, and with several species
each species is also scored on its own), done.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr
from torch import nn

HERE = Path(__file__).resolve().parent


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(HERE.parent / "data" / "panel"))
    p.add_argument("--out", default=str(HERE / "outputs_twoenc"))
    p.add_argument("--folds", type=int, nargs="+")
    p.add_argument("--budgets", type=int, nargs="+", default=[50, 200, 800, 0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--loso", action="store_true", help="also leave each substance out (whole pool)")
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--w-align", type=float, default=1.0)
    p.add_argument("--w-var", type=float, default=1.0)
    p.add_argument("--mask", type=float, default=0.5, help="share of panel entries hidden from E_out")
    p.add_argument("--split-seed", type=int, default=20261203)
    p.add_argument("--cross-species", action="store_true",
                   help="also train on one species and predict the others (whole pool of that species)")
    p.add_argument("--no-species", action="store_true",
                   help="ablation: hide the species from every model (still scored per species)")
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


# ------------------------------------------------------------------ data
class Panel:
    def __init__(self, d, use_species=True):
        d = Path(d)
        with open(d / "metadata.csv") as fh:
            meta = list(csv.DictReader(fh))
        self.n = len(meta)
        self.block = np.array([int(r["block"]) for r in meta])
        sex = np.array([1.0 if r["sex"] == "M" else 0.0 for r in meta], np.float32)
        self.species = np.array([r.get("species", "") for r in meta])
        self.species_names = sorted(set(self.species))
        onehot = [(self.species == sp).astype(np.float32) for sp in self.species_names[1:]] if use_species else []
        self.cov = np.column_stack([sex] + onehot).astype(np.float32)    # sex, species one-hot (first dropped)
        bufk = [k for k in meta[0] if k.split("_")[0] in ("habitat", "hedge", "ppp", "organic")
                and not k.startswith("ppp_sub")]
        self.buf = np.array([[np.log1p(float(r[k])) if not k.startswith("organic") else float(r[k])
                              for k in bufk] for r in meta])
        with open(d / "substances.csv") as fh:
            sub = list(csv.DictReader(fh))
        self.subs = [r["substance"] for r in sub]
        self.S = len(self.subs)
        chem = np.array([[float(r["logKow"]), float(r["logKoa"]), np.log(float(r["DT50_days"]))] for r in sub])
        self.chem = ((chem - chem.mean(0)) / (chem.std(0) + 1e-9)).astype(np.float32)
        si = {s: j for j, s in enumerate(self.subs)}
        self.y_obs = np.zeros((self.n, self.S), np.float32)
        self.y_true = np.zeros((self.n, self.S), np.float32)
        self.cens = np.zeros((self.n, self.S), bool)
        self.llod = np.zeros((self.n, self.S), np.float32)
        with open(d / "hair_panel.csv") as fh:
            for r in csv.DictReader(fh):
                i, j = int(r["id"]), si[r["substance"]]
                self.y_obs[i, j] = float(r["log_conc_obs"])
                self.y_true[i, j] = float(r["log_conc_true"])
                self.cens[i, j] = r["is_censored"] == "1"
                self.llod[i, j] = np.log(float(r["lod"]))
        self.patches = np.load(d / "patches.npy", mmap_mode="r")
        self.channels = json.loads((d / "patch_channels.json").read_text())["channels"]

    def fit_scalers(self, rows):
        c = self.patches.shape[1]
        s1, s2 = np.zeros(c), np.zeros(c)
        rows = np.sort(rows)
        for i in range(0, len(rows), 200):
            p = self.patches[rows[i:i + 200]].astype(np.float64)
            s1 += p.sum(axis=(0, 2, 3))
            s2 += (p ** 2).sum(axis=(0, 2, 3))
        npx = len(rows) * self.patches.shape[2] * self.patches.shape[3]
        self.p_mean = (s1 / npx).astype(np.float32)
        self.p_sd = np.sqrt(np.maximum(s2 / npx - (s1 / npx) ** 2, 1e-12)).astype(np.float32)
        self.y_mean = self.y_obs[rows].mean(0)
        self.y_sd = self.y_obs[rows].std(0) + 1e-6

    def x(self, idx):
        idx = np.asarray(idx)
        o = np.argsort(idx)
        a = np.empty((len(idx),) + self.patches.shape[1:], np.float32)
        a[o] = self.patches[idx[o]]
        return (torch.from_numpy(a) - torch.from_numpy(self.p_mean)[None, :, None, None]) / \
            torch.from_numpy(self.p_sd)[None, :, None, None]


# ------------------------------------------------------------------ networks
def cnn(c_in, c=(16, 32, 32)):
    return nn.Sequential(
        nn.Conv2d(c_in, c[0], 5, stride=2, padding=2), nn.BatchNorm2d(c[0]), nn.ReLU(),
        nn.Conv2d(c[0], c[1], 3, stride=2, padding=1), nn.BatchNorm2d(c[1]), nn.ReLU(),
        nn.Conv2d(c[1], c[2], 3, stride=2, padding=1), nn.BatchNorm2d(c[2]), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten())


class TwoEncoders(nn.Module):
    def __init__(self, c_in, n_cov=1, d=16, e=16):
        super().__init__()
        self.sub = nn.Sequential(nn.Linear(3, e), nn.ReLU(), nn.Linear(e, e))
        self.cnn = cnn(c_in)
        self.e_in = nn.Sequential(nn.Linear(32 + n_cov, 64), nn.ReLU(), nn.Linear(64, d))
        self.phi = nn.Sequential(nn.Linear(2 + e, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, d))
        self.bil = nn.Linear(e, d, bias=False)
        self.dec = nn.Sequential(nn.Linear(2 * d + e, 64), nn.ReLU(), nn.Linear(64, 2))

    def encode_in(self, x, cov):
        return self.e_in(torch.cat([self.cnn(x), cov], 1))

    def encode_out(self, y, c, mask, es):
        """y, c, mask: (B, S); es: (S, e). Mean over the visible entries."""
        B, S = y.shape
        h = self.phi(torch.cat([y[..., None], c[..., None].float(), es[None].expand(B, S, -1)], -1))
        w = mask.float()[..., None]
        return self.rho((h * w).sum(1) / w.sum(1).clamp_min(1.0))

    def decode(self, z, es):
        """z (B, d), es (S, e) -> mu, log_sigma (B, S), standardised scale."""
        B, S = z.shape[0], es.shape[0]
        zz = z[:, None, :].expand(B, S, -1)
        ee = es[None].expand(B, S, -1)
        out = self.dec(torch.cat([zz, ee, zz * self.bil(es)[None]], -1))
        return out[..., 0], out[..., 1].clamp(-4, 3)


def tobit(mu, ls, y, c, l, w):
    """Mean censored negative log-likelihood over entries with weight w (B, S)."""
    s = torch.exp(ls)
    d = torch.distributions.Normal(mu, s)
    ll = torch.where(c, torch.special.log_ndtr((l - mu) / s), d.log_prob(y))
    return -(ll * w).sum() / w.sum().clamp_min(1.0)


def train(D, tr, va, seed, a, two=True, sub_mask=None):
    """sub_mask (S,) bool: substances whose labels may be used (LOSO)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    S = D.S
    m = TwoEncoders(D.patches.shape[1], D.cov.shape[1], a.d)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    ym, ys = torch.from_numpy(D.y_mean), torch.from_numpy(D.y_sd)
    chem = torch.from_numpy(D.chem)
    allow = torch.ones(S, dtype=torch.bool) if sub_mask is None else torch.from_numpy(sub_mask)

    def tens(idx):
        y = (torch.from_numpy(D.y_obs[idx]) - ym) / ys
        lo = (torch.from_numpy(D.llod[idx]) - ym) / ys
        return y, torch.from_numpy(D.cens[idx]), lo

    def loss_on(idx, train_mode=True):
        x, sex = D.x(idx), torch.from_numpy(D.cov[idx])
        y, c, lo = tens(idx)
        es = m.sub(chem)
        w = allow[None].expand(len(idx), S).float()
        z_in = m.encode_in(x, sex)
        mu, ls = m.decode(z_in, es)
        L = tobit(mu, ls, y, c, lo, w)
        if two:
            vis = allow[None] & (torch.rand(len(idx), S) > (a.mask if train_mode else 0.0))
            vis[torch.arange(len(idx)), torch.multinomial(allow.float().expand(len(idx), S), 1)[:, 0]] = True
            z_out = m.encode_out(y, c, vis, es)
            mu2, ls2 = m.decode(z_out, es)
            L = L + tobit(mu2, ls2, y, c, lo, w) + a.w_align * ((z_in - z_out.detach()) ** 2).mean() \
                + a.w_var * torch.relu(1.0 - torch.sqrt(z_out.var(0) + 1e-4)).mean()
        return L, z_in

    best, state, wait = np.inf, None, 0
    for step in range(a.steps):
        m.train()
        b = rng.choice(tr, min(a.batch, len(tr)), replace=False)
        L, _ = loss_on(b)
        opt.zero_grad()
        L.backward()
        opt.step()
        if (step + 1) % 25 == 0:
            m.eval()
            with torch.no_grad():
                x, sex = D.x(va), torch.from_numpy(D.cov[va])
                y, c, lo = tens(va)
                mu, ls = m.decode(m.encode_in(x, sex), m.sub(chem))
                v = float(tobit(mu, ls, y, c, lo, allow[None].expand(len(va), S).float()))
            if v < best - 1e-4:
                best, state, wait = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 12:
                    break
    m.load_state_dict(state)
    m.eval()
    return m


def predict(m, D, idx):
    with torch.no_grad():
        out_mu, out_s = [], []
        es = m.sub(torch.from_numpy(D.chem))
        for i in range(0, len(idx), 256):
            b = idx[i:i + 256]
            mu, ls = m.decode(m.encode_in(D.x(b), torch.from_numpy(D.cov[b])), es)
            out_mu.append(mu.numpy())
            out_s.append(np.exp(ls.numpy()))
    return np.concatenate(out_mu) * D.y_sd + D.y_mean, np.concatenate(out_s) * D.y_sd


def tobit_linear(X, y, c, l, tr):
    mu0, sd0 = X[tr].mean(0), X[tr].std(0) + 1e-9
    Xs = (X - mu0) / sd0
    A, yt, ct, lt = Xs[tr], y[tr], c[tr], l[tr]
    k = A.shape[1]
    yl, ysc = yt.mean(), yt.std() + 1e-6

    def nlp(th):
        s = np.exp(th[-1])
        mu = th[0] + A @ th[1:k + 1]
        ll = np.where(ct, norm.logcdf((lt - mu) / s), norm.logpdf(yt, mu, s))
        return -(ll.sum() + norm.logpdf(th[1:k + 1], 0, ysc).sum())

    r = minimize(nlp, np.r_[yl, np.zeros(k), np.log(ysc)], method="L-BFGS-B")
    return r.x[0] + Xs @ r.x[1:k + 1], float(np.exp(r.x[-1]))


def scores(D, test, j, mu, sg):
    yt = D.y_true[test, j]
    yo, c, l = D.y_obs[test, j], D.cens[test, j], D.llod[test, j]
    lpd = np.where(c, norm.logcdf(l, mu, sg), norm.logpdf(yo, mu, sg))
    lo, hi = norm.ppf(0.05, mu, sg), norm.ppf(0.95, mu, sg)
    return {"spearman_true": float(spearmanr(mu, yt)[0]), "rmse_true": float(np.sqrt(np.mean((mu - yt) ** 2))),
            "coverage90_true": float(np.mean((lo <= yt) & (yt <= hi))), "lpd_mean": float(lpd.mean())}


def run_fold(a, D, k, nb, out, log):
    val_block = (k + 1) % nb
    test = np.flatnonzero(D.block == k)
    pool = np.flatnonzero((D.block != k) & (D.block != val_block))
    D.fit_scalers(pool)
    perm = np.random.default_rng([a.split_seed, k]).permutation(pool)
    rows = []
    X = np.column_stack([D.buf, D.cov])
    groups = [("all", np.ones(len(test), bool))]
    if len(D.species_names) > 1:
        groups += [(sp, D.species[test] == sp) for sp in D.species_names]

    def emit(model, nl, held, j, mu, sg):
        for g, sel in groups:
            if sel.sum() < 5:
                continue
            rows.append({"fold": k, "model": model, "n_labels": nl, "held_out": held, "substance": D.subs[j],
                         "species": g, **scores(D, test[sel], j, mu[sel], sg[sel])})

    for N in a.budgets:
        nl = len(perm) if N <= 0 or N >= len(perm) else N
        lab = perm[:nl]
        n_va = max(10, int(round(0.2 * nl)))
        sh = np.random.default_rng([a.split_seed, k, nl]).permutation(lab)
        tr, va = sh[n_va:], sh[:n_va]
        for j in range(D.S):                                   # baseline: MIND buffers, one Tobit per substance
            mu, sg = tobit_linear(X, D.y_obs[:, j], D.cens[:, j], D.llod[:, j], np.sort(lab))
            emit("mind_tobit", nl, "", j, mu[test], np.full(len(test), sg))
        for two, name in ((True, "two_encoders"), (False, "multi_output_cnn")):
            preds = []
            for sd in a.seeds:
                t0 = time.perf_counter()
                m = train(D, tr, va, sd + 100 * k, a, two=two)
                preds.append(predict(m, D, test))
                log(f"  fold {k} N={nl} {name} seed {sd}: {time.perf_counter() - t0:.0f} s")
            mu = np.mean([p[0] for p in preds], 0)
            sg = np.sqrt(np.mean([p[1] ** 2 for p in preds], 0))
            for j in range(D.S):
                emit(name, nl, "", j, mu[:, j], sg[:, j])
    if a.loso:
        nl = len(perm)
        n_va = max(10, int(round(0.2 * nl)))
        sh = np.random.default_rng([a.split_seed, k, nl]).permutation(perm)
        tr, va = sh[n_va:], sh[:n_va]
        for j in range(D.S):
            mask = np.ones(D.S, bool)
            mask[j] = False
            for two, name in ((True, "two_encoders"), (False, "multi_output_cnn")):
                t0 = time.perf_counter()
                m = train(D, tr, va, 7 + 100 * k + j, a, two=two, sub_mask=mask)
                mu, sg = predict(m, D, test)
                emit(name, nl, D.subs[j], j, mu[:, j], sg[:, j])
                r_all = next(r for r in reversed(rows) if r["species"] == "all")
                log(f"  fold {k} LOSO {D.subs[j]} {name}: {time.perf_counter() - t0:.0f} s, "
                    f"Spearman {r_all['spearman_true']:.2f}")
    if a.cross_species and len(D.species_names) > 1:
        cov_full = D.cov
        D.cov = cov_full[:, :1]                               # sex only: the training species is constant
        Xs = np.column_stack([D.buf, D.cov])
        try:
            for src in D.species_names:
                pool_s = perm[D.species[perm] == src]
                nl = len(pool_s)
                n_va = max(10, int(round(0.2 * nl)))
                sh = np.random.default_rng([a.split_seed, k, nl, 1]).permutation(pool_s)
                tr, va = sh[n_va:], sh[:n_va]
                held = f"species:{src}"
                for j in range(D.S):
                    mu, sg = tobit_linear(Xs, D.y_obs[:, j], D.cens[:, j], D.llod[:, j], np.sort(pool_s))
                    emit("mind_tobit", nl, held, j, mu[test], np.full(len(test), sg))
                for two, name in ((True, "two_encoders"), (False, "multi_output_cnn")):
                    t0 = time.perf_counter()
                    preds = [predict(train(D, tr, va, 11 + sd + 100 * k, a, two=two), D, test) for sd in a.seeds]
                    mu = np.mean([p[0] for p in preds], 0)
                    sg = np.sqrt(np.mean([p[1] ** 2 for p in preds], 0))
                    for j in range(D.S):
                        emit(name, nl, held, j, mu[:, j], sg[:, j])
                    log(f"  fold {k} trained on {src} ({nl}) {name}: {time.perf_counter() - t0:.0f} s")
        finally:
            D.cov = cov_full
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    D = Panel(a.data, use_species=not a.no_species)
    nb = int(D.block.max()) + 1
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    (root / "args.json").write_text(json.dumps(vars(a), indent=1))
    for k in (a.folds if a.folds is not None else range(nb)):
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
        log(f"fold {k}: N={D.n}, S={D.S}, channels {D.channels}")
        run_fold(a, D, k, nb, out, log)
        (out / "train.log").write_text("\n".join(lines) + "\n")
        (out / "done.json").write_text(json.dumps({"fold": k, "seconds": round(time.perf_counter() - t0, 1)}))


if __name__ == "__main__":
    main()
