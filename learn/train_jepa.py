#!/usr/bin/env python3
"""Part A — JEPA with a small spatial CNN (PyTorch, CPU) and a supervised CNN of
the same capacity, split strictly by spatial block.

    .venv/bin/python learn/train_jepa.py                    # 3 seeds, test block 7, val block 6
    .venv/bin/python learn/train_jepa.py --seeds 0 --epochs 10   # quick run
    .venv/bin/python learn/train_jepa.py --privileged-targets   # positive control (leaky)
    .venv/bin/python learn/train_jepa.py --multiscale           # + 512 m coarse patch

Block-wise cross-validation and label-budget curves: learn/run_cv.py.

Views
- context x (available at test time): 1 m patch [6, 128, 128] (+ optionally the
  512 m patch at 8 m [6, 64, 64]) + chemistry and sex (logKow, logKoa, log DT50,
  sex; species one-hot, constant here);
- target y (training only): hourly trajectory [C, T]. By default it holds
  position, habitat, hedge, activity and external deposit (C = 6). The internal
  concentrations c_central and c_hair are LEFT OUT: the final c_hair is the
  label, so a target view that contains them leaks the labels of every training
  individual into the "self-supervised" pre-training. --privileged-targets puts
  them back, as a positive control only.

JEPA objective (latent dimension d = 8)
    s_x = E_theta(x)        s_hat = P_phi(s_x)
    s_on = E_y(y)           s_ema = E_ema(y)      (E_ema = EMA of E_y, no gradient)
    L = 25 [ |s_hat - sg(s_ema)|^2 + |sg(s_hat) - s_on|^2 ]
        + 25 [ var(s_hat) + var(s_on) ] + 10 [ cov(s_hat) + cov(s_on) ]
The two views differ in nature (raster vs time series), so the target encoder
cannot be an EMA of the context encoder as in I-JEPA. It is a separate online
encoder E_y, trained to stay close to what the context can predict (second
term, stop-gradient on s_hat) and kept from collapsing by VICReg variance and
covariance terms; its EMA copy E_ema gives the stop-gradient targets of the
prediction loss (first term), as in BYOL / I-JEPA.

After training, E_theta and P_phi are frozen and s_hat = P_phi(E_theta(x)) —
computed from x only, hence available at test time — is exported for every
individual to outputs/jepa_embeddings.csv, for the Bayesian GLM (Part B).

Supervised baseline: the same E_theta + a linear head, trained directly on
log_conc_obs with a censored (Tobit) likelihood, and, as a control, on
log_conc_true with an MSE (one seed). Here it uses every training label and
early-stops on the validation block; run_cv.py trains it on a label budget
instead, with early stopping on a part of that budget only.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from jepa.data import PRIVILEGED_CHANNELS, Prepared                 # noqa: E402
from jepa.losses import (censored_metrics, collapse_diag, excitation,  # noqa: E402
                         point_metrics, supply_diag, tobit_nll, vicreg_cov,
                         vicreg_var)
from jepa.nets import ContextEncoder, Predictor, Supervised, TargetEncoder  # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(HERE.parent / "data"))
    p.add_argument("--out", default=str(HERE / "outputs"))
    p.add_argument("--test-blocks", type=int, nargs="+", default=[7])
    p.add_argument("--val-blocks", type=int, nargs="+", default=[6])
    p.add_argument("--target-deposit", choices=["true", "analyst"], default="analyst",
                   help="deposit channel of the JEPA target view (see run_cv.py)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--sup-epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--ema", type=float, default=0.99)
    p.add_argument("--threads", type=int, default=4, help="CPU threads (max 4 on this machine)")
    p.add_argument("--no-control", action="store_true", help="skip the supervised control on log_conc_true")
    p.add_argument("--skip-supervised", action="store_true", help="JEPA only")
    p.add_argument("--privileged-targets", action="store_true",
                   help="keep c_central and c_hair in the target view (positive control: leaks the labels)")
    p.add_argument("--drop-target-channels", nargs="*", default=[],
                   help="further trajectory channels removed from the target view (ablation)")
    p.add_argument("--multiscale", action="store_true",
                   help="add the 512 m coarse patch (patches_coarse.npy) to the context encoder")
    p.add_argument("--sup-steps", type=int, default=600,
                   help="gradient steps of the supervised CNN when trained on a label budget (run_cv.py)")
    p.add_argument("--var-weight", type=float, default=25.0, help="VICReg variance weight")
    p.add_argument("--cov-weight", type=float, default=10.0,
                   help="VICReg covariance weight (10: largest val effective rank with min var >= 0.3 among 1, 10, 25)")
    return p.parse_args()


def batches(idx, bs, rng, shuffle=True):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        if shuffle and len(b) < 8:          # too small for BatchNorm / variance terms
            continue
        yield b


@torch.no_grad()
def embed_stages(D, enc, pred, tgt, idx, bs=256):
    """Every stage of the context branch, for the capacity diagnostics:
    f = pre-head encoder features, s_x = E_theta(x), s_hat = P_phi(s_x) (the
    endpoint the VICReg terms act on), plus s_y from the target encoder."""
    enc.eval(), pred.eval(), tgt.eval()
    f, sx, sh, sy = [], [], [], []
    for b in batches(idx, bs, None, shuffle=False):
        p, t, y = D.batch(b)
        ff = enc.features(p, t)
        xx = enc.head(ff)
        f.append(ff.numpy()), sx.append(xx.numpy())
        sh.append(pred(xx).numpy()), sy.append(tgt(y).numpy())
    return tuple(np.concatenate(v) for v in (f, sx, sh, sy))


def embed(D, enc, pred, tgt, idx, bs=256):
    _, _, sh, sy = embed_stages(D, enc, pred, tgt, idx, bs)
    return sh, sy


def train_jepa(D, a, seed, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_tab = D.tab.shape[1]
    enc, pred = ContextEncoder(n_tab, a.d, coarse=D.use_coarse, n_in=D.patches.shape[1]), Predictor(a.d)
    tgt = TargetEncoder(D.traj.shape[1], a.d)
    ema = copy.deepcopy(tgt)
    for q in ema.parameters():
        q.requires_grad_(False)
    params = list(enc.parameters()) + list(pred.parameters()) + list(tgt.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    hist = []
    for ep in range(a.epochs):
        enc.train(), pred.train(), tgt.train()
        tot = []
        for b in batches(D.split.train, a.batch, rng):
            p, t, y = D.batch(b)
            s_hat = pred(enc(p, t))
            s_on = tgt(y)
            with torch.no_grad():
                s_ema = ema(y)
            l_pred = F.mse_loss(s_hat, s_ema)
            l_on = F.mse_loss(s_on, s_hat.detach())
            loss = 25 * (l_pred + l_on) + a.var_weight * (vicreg_var(s_hat) + vicreg_var(s_on)) \
                + a.cov_weight * (vicreg_cov(s_hat) + vicreg_cov(s_on))
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for qe, qo in zip(ema.parameters(), tgt.parameters()):
                    qe.mul_(a.ema).add_(qo.detach(), alpha=1 - a.ema)
            tot.append(l_pred.item())
        fv, sxv, sh, se = embed_stages(D, enc, pred, ema, D.split.val)
        dh, de = collapse_diag(sh), collapse_diag(se)
        cap = supply_diag([("f", fv), ("s_x", sxv), ("s_hat", sh)])
        cap["exc_s_y"] = float(excitation(se))
        val_pred = float(((sh - se) ** 2).mean())
        hist.append({"epoch": ep + 1, "train_pred_mse": float(np.mean(tot)), "val_pred_mse": val_pred,
                     "val_min_var_shat": dh["min_var"], "val_eff_rank_shat": dh["eff_rank"],
                     "val_min_var_sy": de["min_var"], "val_eff_rank_sy": de["eff_rank"],
                     "val_capacity": cap})
        if ep == 0 or (ep + 1) % 5 == 0 or ep + 1 == a.epochs:
            log(f"    seed {seed} epoch {ep + 1:3d}: pred MSE train {np.mean(tot):.3f} val {val_pred:.3f} | "
                f"s_hat min var {dh['min_var']:.3f} eff.rank {dh['eff_rank']:.2f}/{a.d} | "
                f"s_y min var {de['min_var']:.3f} eff.rank {de['eff_rank']:.2f}/{a.d}")
            log(f"      capacity: exc f {cap['exc_f']:.3f} ({cap['dim_f']}d) -> s_x {cap['exc_s_x']:.3f} "
                f"-> s_hat {cap['exc_s_hat']:.3f} | s_y {cap['exc_s_y']:.3f} | "
                f"transmission f->s_x {cap['tr_f_s_x']:.3f}, s_x->s_hat {cap['tr_s_x_s_hat']:.3f}")
    # freeze
    for m in (enc, pred, ema):
        m.eval()
        for q in m.parameters():
            q.requires_grad_(False)
    return enc, pred, ema, hist


def linear_probe(Xtr, ytr, Xte, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
    return np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd]) @ beta


def train_supervised(D, a, seed, target, log, train_idx=None, val_idx=None, steps=None, init_enc=None,
                     enc_lr_mult=1.0):
    """Same E_theta + linear head. Default: all training blocks, `sup_epochs` epochs,
    early stopping on the validation block. With train_idx / val_idx / steps (label
    budget, run_cv.py): `steps` gradient steps on train_idx, the model is evaluated
    25 times and the best one on val_idx is kept. init_enc: state dict of a pre-trained
    context encoder (JEPA fine-tuning), trained with learning rate lr x enc_lr_mult."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_idx = D.split.train if train_idx is None else np.asarray(train_idx)
    va_idx = D.split.val if val_idx is None else np.asarray(val_idx)
    yv = D.y_obs if target == "obs" else D.y_true
    model = Supervised(D.tab.shape[1], a.d, yv[tr_idx].mean(), yv[tr_idx].std(), coarse=D.use_coarse,
                       n_in=D.patches.shape[1])
    if init_enc is not None:
        model.enc.load_state_dict(init_enc)
        rest = [q for nm, q in model.named_parameters() if not nm.startswith("enc.")]
        opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": a.lr * enc_lr_mult},
                                 {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    y = torch.from_numpy(yv)
    cens = torch.from_numpy(D.cens)
    lod = torch.from_numpy(D.log_lod)

    def loss_fn(pr, b):
        if target == "obs":
            return tobit_nll(pr, y[b], cens[b], lod[b], model.log_sigma)
        return F.mse_loss(pr, y[b])

    def epochs():                                       # endless stream of shuffled batches
        while True:
            yield from batches(tr_idx, a.batch, rng)

    n_steps = steps if steps is not None else a.sup_epochs * max(1, len(list(batches(tr_idx, a.batch, rng))))
    every = max(1, n_steps // 25)
    best, best_state = np.inf, None
    stream = epochs()
    model.train()
    for step in range(1, n_steps + 1):
        b = next(stream)
        p, t, _ = D.batch(b)
        loss = loss_fn(model(p, t), torch.from_numpy(b))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0 or step == n_steps:
            model.eval()
            with torch.no_grad():
                vl = np.mean([loss_fn(model(*D.batch(b)[:2]), torch.from_numpy(b)).item()
                              for b in batches(va_idx, 256, None, shuffle=False)])
            if vl < best:                               # early stopping (val block or label split)
                best, best_state = vl, copy.deepcopy(model.state_dict())
            model.train()
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pr = np.concatenate([model(*D.batch(b)[:2]).numpy()
                             for b in batches(np.arange(D.n), 256, None, shuffle=False)])
    log(f"    supervised ({target}) seed {seed}: best val loss {best:.3f}, "
        f"sigma {float(torch.exp(model.log_sigma.detach())):.3f}")
    return pr, float(torch.exp(model.log_sigma.detach()))


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    log("Part A — JEPA + supervised CNN (CPU, %d threads)" % a.threads)
    D = Prepared(a.data, (a.test_blocks, a.val_blocks), log, coarse=a.multiscale, target_deposit=a.target_deposit)
    D.use_coarse = a.multiscale
    drop = list(a.drop_target_channels) + ([] if a.privileged_targets else PRIVILEGED_CHANNELS)
    D.set_target_view(drop)
    log(f"  target view: {D.target_channels}"
        + ("  [PRIVILEGED: contains the label channel c_hair, positive control only]"
           if a.privileged_targets else ""))
    if a.multiscale:
        log(f"  multi-scale context: + coarse patch {D.coarse.shape}")
    te, tr = D.split.test, D.split.train
    split_lab = D.split.label(D.n)
    res = {"args": vars(a), "tabular": D.tab_names, "jepa": {}, "supervised": {}}

    # ------------------------------------------------------------------ JEPA
    emb_rows, tgt_rows = [], []
    for seed in a.seeds:
        ts = time.perf_counter()
        log(f"  JEPA seed {seed}")
        enc, pred, ema, hist = train_jepa(D, a, seed, log)
        fa, sxa, sh, se = embed_stages(D, enc, pred, ema, np.arange(D.n))
        # linear probes: what the frozen s_hat (+ chemistry) and the privileged s_y carry
        pr_hat = linear_probe(np.column_stack([sh[tr], D.tab[tr]]), D.y_true[tr],
                              np.column_stack([sh[te], D.tab[te]]))
        pr_sy = linear_probe(np.column_stack([se[tr], D.tab[tr]]), D.y_true[tr],
                             np.column_stack([se[te], D.tab[te]]))
        cap_te = supply_diag([("f", fa[te]), ("s_x", sxa[te]), ("s_hat", sh[te])])
        cap_te["exc_s_y"] = float(excitation(se[te]))
        res["jepa"][seed] = {"history": hist, "test_diag_shat": collapse_diag(sh[te]),
                             "test_diag_sy": collapse_diag(se[te]),
                             "test_capacity": cap_te,
                             "probe_shat_tab": point_metrics(pr_hat, D.y_true[te]),
                             "probe_sy_tab_privileged": point_metrics(pr_sy, D.y_true[te]),
                             "seconds": round(time.perf_counter() - ts, 1)}
        log(f"    frozen: test s_hat eff.rank {res['jepa'][seed]['test_diag_shat']['eff_rank']:.2f}, "
            f"linear probe s_hat+chem -> log_conc_true: RMSE {res['jepa'][seed]['probe_shat_tab']['rmse_true']:.3f}, "
            f"Spearman {res['jepa'][seed]['probe_shat_tab']['spearman_true']:.3f} "
            f"(privileged s_y+chem: Spearman {res['jepa'][seed]['probe_sy_tab_privileged']['spearman_true']:.3f})")
        for i in range(D.n):
            base = {"id": int(D.meta["id"][i]), "block": int(D.meta["block"][i]), "split": split_lab[i], "seed": seed}
            emb_rows.append({**base, **{f"shat_{k + 1}": f"{sh[i, k]:.6g}" for k in range(a.d)}})
            tgt_rows.append({**base, **{f"sy_{k + 1}": f"{se[i, k]:.6g}" for k in range(a.d)}})
    for name, rows in (("jepa_embeddings.csv", emb_rows), ("jepa_targets_privileged.csv", tgt_rows)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # ------------------------------------------------------------ supervised
    sup_rows = []
    runs = [] if a.skip_supervised else \
        [("obs", s) for s in a.seeds] + ([] if a.no_control else [("true", a.seeds[0])])
    for target, seed in runs:
        pr, sigma = train_supervised(D, a, seed, target, log)
        m = point_metrics(pr[te], D.y_true[te])
        if target == "obs":
            m.update(censored_metrics(pr[te], sigma, D.y_obs[te], D.cens[te], D.log_lod[te], D.y_true[te]))
        res["supervised"][f"{target}_seed{seed}"] = {**m, "sigma": sigma}
        for i in range(D.n):
            sup_rows.append({"id": int(D.meta["id"][i]), "block": int(D.meta["block"][i]), "split": split_lab[i],
                             "seed": seed, "target": target, "pred": f"{pr[i]:.6g}", "sigma": f"{sigma:.6g}"})
    if sup_rows:
        with open(out / "supervised_predictions.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sup_rows[0]))
            w.writeheader()
            w.writerows(sup_rows)

    res["seconds_total"] = round(time.perf_counter() - t0, 1)
    (out / "jepa_metrics.json").write_text(json.dumps(res, indent=1, default=str))
    # summary
    log("\n  Summary on the TEST block(s) " + str(a.test_blocks))
    for seed, r in res["jepa"].items():
        log(f"    JEPA seed {seed}: eff.rank s_hat {r['test_diag_shat']['eff_rank']:.2f}, "
            f"min var {r['test_diag_shat']['min_var']:.3f}; probe RMSE {r['probe_shat_tab']['rmse_true']:.3f} "
            f"Spearman {r['probe_shat_tab']['spearman_true']:.3f}")
    for k, r in res["supervised"].items():
        extra = (f", cov90(obs) {r['coverage90_obs']:.2f}, lpd {r['lpd_mean']:.3f}" if "lpd_mean" in r else "")
        log(f"    supervised {k}: RMSE {r['rmse_true']:.3f}, Spearman {r['spearman_true']:.3f}{extra}")
    log(f"  total {res['seconds_total']} s -> {out}")
    (out / "train_jepa.log").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
