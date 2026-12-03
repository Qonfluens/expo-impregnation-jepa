#!/usr/bin/env python3
"""Sanity checks of a generated data set (shapes, NaN, censoring, signal).

    python3 tools/check_outputs.py [data_dir]

Also fits a leave-one-block-out linear baseline (MIND-like buffers +
substance properties) on log_conc_true, to show what the fixed buffers
explain, and checks that the distractor channels carry no signal.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data")
P = np.load(d / "patches.npy", mmap_mode="r")
T = np.load(d / "trajectories.npy", mmap_mode="r")
with open(d / "metadata.csv") as fh:
    rows = list(csv.DictReader(fh))
N = len(rows)
col = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
pc = json.loads((d / "patch_channels.json").read_text())["channels"]
tc = json.loads((d / "trajectories_channels.json").read_text())["channels"]

ok = True
def check(cond, msg):
    global ok
    print(("OK   " if cond else "FAIL ") + msg)
    ok &= bool(cond)

check(P.shape[0] == N == T.shape[0], f"N = {N} in patches, trajectories and metadata")
check(P.shape[1] == len(pc) and P.shape[2] == P.shape[3], f"patches {P.shape} {P.dtype}, channels {pc}")
check(T.shape[2] == len(tc), f"trajectories {T.shape}, channels {tc}")
check(all(np.isfinite(P[i:i + 200]).all() for i in range(0, N, 200)) and np.isfinite(T).all(),
      "no NaN / Inf in the tensors")
y = col("log_conc_true")
yo, cens, lod = col("log_conc_obs"), col("is_censored").astype(bool), col("lod")
check(np.isfinite(y).all(), "log_conc_true finite")
check(np.allclose(yo[cens], np.log(lod[cens]), atol=1e-6), "censored rows: log_conc_obs = log(lod)")
check((yo[~cens] >= np.log(lod[~cens]) - 1e-6).all(), "uncensored rows: log_conc_obs >= log(lod)")
hair_end = np.log(T[:, -1, tc.index("c_hair")])
check(np.allclose(hair_end, y, atol=1e-4), "last c_hair of the trajectory = exp(log_conc_true)")
blk = col("block").astype(int)
check(col("hs_nest").min() > 0, "every nest on a cell with HS > 0 (nests drawn with probability HS)")
print(f"     censored share {cens.mean():.1%}; per block "
      + " ".join(f"{b}:{cens[blk == b].mean():.0%}" for b in np.unique(blk)))

# movement vs ranges from the literature
sex = np.array([r["sex"] for r in rows])
if "home_range_ha" in rows[0] and np.isfinite(col("home_range_ha")).all():
    for lab, k, ref in [("distance per night (m)", "mean_dist_night_m", "lit. 402 / 1093"),
                        ("home range, last 7 nights (ha)", "home_range_ha", "lit. 0.25-0.75 / 1.22-2.11"),
                        ("share of 10-min steps > 5 m", "share_steps_moving", "lit. M 0.774-0.827"),
                        ("returns to the nest per night", "returns_per_night", "lit. rare")]:
        v = col(k)
        print(f"     {lab:<34} F {v[sex == 'F'].mean():8.3f}  M {v[sex == 'M'].mean():8.3f}   {ref}")
    v = col("mean_step_10min_m")
    print(f"     {'mean 10-min step, both sexes (m)':<34} {v.mean():8.2f}            lit. 15.2 +/- 2.3")

# signal: exposure and buffers vs log concentration (Spearman-like: ranks)
rank = lambda v: np.argsort(np.argsort(v)).astype(float)  # noqa: E731
corr = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])  # noqa: E731
print(f"     rank corr. log_conc_true ~ ext_exposure_mean   {corr(y, col('ext_exposure_mean')):+.2f}")
for r in (20, 100, 500):
    print(f"     rank corr. log_conc_true ~ ppp_obs_mean_{r:<4}    {corr(y, col(f'ppp_obs_mean_{r}')):+.2f}")
for c in ("distract_1", "distract_2"):
    v = np.asarray(P[:, pc.index(c)], dtype=np.float32).mean(axis=(1, 2))
    rc = corr(y, v)
    thr = max(0.1, 3 / np.sqrt(N))          # 3 standard errors under no signal
    check(abs(rc) < thr, f"distractor {c}: rank corr. with log_conc_true {rc:+.3f} (|.| < {thr:.2f})")

# leave-one-block-out linear baseline (buffers + substance properties)
feats = [k for k in rows[0] if k.split("_")[-1] in ("20", "100", "500")] + ["logKow", "logKoa", "DT50_days"]
X = np.column_stack([np.log1p(np.maximum(col(k), 0)) if "ratio" not in k and k != "logKow" and k != "logKoa"
                     else col(k) for k in feats])
if len(np.unique(blk)) < 2:
    print("     (one block only: no leave-one-block-out baseline)")
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)
pred = np.empty(N)
for b in np.unique(blk):
    tr, te = blk != b, blk == b
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    A = np.column_stack([np.ones(tr.sum()), (X[tr] - mu) / sd])
    beta = np.linalg.lstsq(A, y[tr], rcond=None)[0]
    pred[te] = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd]) @ beta
r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
print(f"     leave-one-block-out linear baseline (MIND buffers + substance): R2 = {r2:.2f} "
      f"(the gap to 1 is what movement, kinetics and noise add)")
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
