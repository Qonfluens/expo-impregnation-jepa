"""Data: loading, split by spatial block, normalisation fitted on TRAIN only.

No information from the validation or test blocks enters any statistic used
for training (channel means and SDs, tabular scaling, trajectory scaling).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

TAB_COLS = ["logKow", "logKoa", "log_DT50", "sex_M"]   # + species one-hot (dropped when constant)


def read_meta(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    out = {}
    for k, v in cols.items():
        try:
            out[k] = np.array([float(x) if x != "" else np.nan for x in v])
        except ValueError:
            out[k] = np.array(v)
    return out


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def label(self, n):
        s = np.full(n, "unused", dtype=object)
        s[self.train], s[self.val], s[self.test] = "train", "val", "test"
        return s


def split_by_block(block, test_blocks, val_blocks):
    block = block.astype(int)
    te = np.isin(block, test_blocks)
    va = np.isin(block, val_blocks)
    if (te & va).any():
        raise ValueError("a block cannot be both val and test")
    tr = ~te & ~va
    return Split(np.flatnonzero(tr), np.flatnonzero(va), np.flatnonzero(te))


class Prepared:
    """Everything the models need, as numpy arrays + train-fitted scalers."""

    def __init__(self, data_dir, split_args, log=print):
        d = Path(data_dir)
        self.meta = read_meta(d / "metadata.csv")
        self.n = len(self.meta["id"])
        self.split = split_by_block(self.meta["block"], *split_args)
        tr = self.split.train
        # ---- patches: kept in float16 (376 MB), converted per batch
        self.patches = np.load(d / "patches.npy")
        assert self.patches.shape[0] == self.n and self.patches.shape[1] == 6
        s1 = np.zeros(6)
        s2 = np.zeros(6)
        for i in range(0, len(tr), 200):
            p = self.patches[tr[i:i + 200]].astype(np.float64)
            s1 += p.sum(axis=(0, 2, 3))
            s2 += (p ** 2).sum(axis=(0, 2, 3))
        npx = len(tr) * self.patches.shape[2] * self.patches.shape[3]
        self.p_mean = (s1 / npx).astype(np.float32)
        self.p_std = np.sqrt(np.maximum(s2 / npx - (s1 / npx) ** 2, 1e-12)).astype(np.float32)
        # ---- tabular: chemistry + sex (+ species one-hot if several species)
        m = self.meta
        tab = [m["logKow"], m["logKoa"], np.log(m["DT50_days"]), (m["sex"] == "M").astype(float)]
        names = list(TAB_COLS)
        species = np.unique(m["species"])
        for sp in species:
            tab.append((m["species"] == sp).astype(float))
            names.append(f"species_{sp.replace(' ', '_')}")
        tab = np.stack(tab, 1)
        sd = tab[tr].std(0)
        keep = sd > 1e-12
        if not keep.all():
            log(f"  tabular: dropped constant columns {[n for n, k in zip(names, keep) if not k]} "
                f"(one species only: the encoding is kept for the transfer, it carries no information here)")
        self.tab_names = [n for n, k in zip(names, keep) if k]
        tab = tab[:, keep]
        self.tab = ((tab - tab[tr].mean(0)) / tab[tr].std(0)).astype(np.float32)
        # ---- trajectories [N, T, 8] -> transformed, standardised -> [N, 8, T]
        tj = np.load(d / "trajectories.npy").astype(np.float32)
        ch = json.loads((d / "trajectories_channels.json").read_text())["channels"]
        tj[:, :, ch.index("x_rel_m")] /= 50.0
        tj[:, :, ch.index("y_rel_m")] /= 50.0
        for c in ("ext_deposit", "c_central", "c_hair"):
            k = ch.index(c)
            v = tj[tr][:, :, k]
            ref = np.median(v[v > 0]) if (v > 0).any() else 1.0
            tj[:, :, k] = np.log1p(np.maximum(tj[:, :, k], 0) / ref)
        mu = tj[tr].mean(axis=(0, 1))
        sdv = tj[tr].std(axis=(0, 1)) + 1e-6
        self.traj = np.ascontiguousarray(((tj - mu) / sdv).transpose(0, 2, 1)).astype(np.float32)
        self.traj_channels = ch
        # ---- targets
        self.y_obs = m["log_conc_obs"].astype(np.float32)
        self.y_true = m["log_conc_true"].astype(np.float32)
        self.cens = m["is_censored"].astype(bool)
        self.log_lod = np.log(m["lod"]).astype(np.float32)
        bad = np.abs(self.y_obs[self.cens] - self.log_lod[self.cens]).max() if self.cens.any() else 0
        if bad > 1e-4:
            raise ValueError("metadata: log_conc_obs != log(lod) on censored rows")
        log(f"  data: N={self.n}, patches {self.patches.shape} {self.patches.dtype}, "
            f"trajectories {self.traj.shape} (as [N, C, T]), tabular {self.tab_names}")
        log(f"  split by block: train {len(self.split.train)} (blocks "
            f"{sorted(set(m['block'][self.split.train].astype(int).tolist()))}), val {len(self.split.val)}, "
            f"test {len(self.split.test)} ; censored in train {self.cens[tr].mean():.0%}")

    def batch(self, idx):
        p = torch.from_numpy(self.patches[idx].astype(np.float32))
        p = (p - torch.from_numpy(self.p_mean)[None, :, None, None]) / torch.from_numpy(self.p_std)[None, :, None, None]
        return (p, torch.from_numpy(self.tab[idx]), torch.from_numpy(self.traj[idx]))
