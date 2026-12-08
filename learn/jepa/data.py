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
PRIVILEGED_CHANNELS = ["c_central", "c_hair"]          # internal concentrations: c_hair(end) IS the label
# deposit along the track: "true" = from the simulator's true deposit field (ext_deposit);
# "analyst" = read from the analyst's map (ext_deposit_obs), what a simulator fed with real inputs records
DEPOSIT_CHANNELS = {"true": "ext_deposit", "analyst": "ext_deposit_obs"}
# optional (generate.py --set tracks.crop_channels=true): drift footprint of each crop along the
# track, substance-blind. Only the "crops" JEPA variant puts them in its target view.
CROP_TRACK_PREFIX = "crop_fp_"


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


def channel_stats(arr, rows):
    """Per-channel mean and SD of arr[rows] (chunked, float64)."""
    c = arr.shape[1]
    s1, s2 = np.zeros(c), np.zeros(c)
    for i in range(0, len(rows), 200):
        p = arr[np.sort(rows[i:i + 200])].astype(np.float64)
        s1 += p.sum(axis=(0, 2, 3))
        s2 += (p ** 2).sum(axis=(0, 2, 3))
    npx = len(rows) * arr.shape[2] * arr.shape[3]
    return ((s1 / npx).astype(np.float32),
            np.sqrt(np.maximum(s2 / npx - (s1 / npx) ** 2, 1e-12)).astype(np.float32))


class Prepared:
    """Everything the models need, as numpy arrays + train-fitted scalers.

    Patches are memory-mapped (float16 on disk, converted per batch). With
    coarse=True the 512 m patch (patches_coarse.npy) is loaded too; it is fed
    to the models only while `use_coarse` is True."""

    def __init__(self, data_dir, split_args, log=print, coarse=False, target_deposit="true"):
        d = Path(data_dir)
        self.meta = read_meta(d / "metadata.csv")
        self.n = len(self.meta["id"])
        self.split = split_by_block(self.meta["block"], *split_args)
        tr = self.split.train
        # ---- patches: float16 memory map (376 MB), converted per batch
        self.patches = np.load(d / "patches.npy", mmap_mode="r")
        self.patch_channels = json.loads((d / "patch_channels.json").read_text())["channels"]
        assert self.patches.shape[0] == self.n and self.patches.shape[1] == len(self.patch_channels)
        self.p_mean, self.p_std = channel_stats(self.patches, tr)
        self.coarse, self.use_coarse = None, False
        if coarse:
            f = d / "patches_coarse.npy"
            if not f.exists():
                raise FileNotFoundError(f"{f}: regenerate the data with generate.py (coarse patch)")
            self.coarse = np.load(f, mmap_mode="r")
            self.c_mean, self.c_std = channel_stats(self.coarse, tr)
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
                f"(one species only: the encoding is kept for multi-species data, it carries no information here)")
        self.tab_names = [n for n, k in zip(names, keep) if k]
        tab = tab[:, keep]
        self.tab = ((tab - tab[tr].mean(0)) / tab[tr].std(0)).astype(np.float32)
        # ---- trajectories [N, T, C] -> transformed, standardised -> [N, C, T]
        tj = np.load(d / "trajectories.npy").astype(np.float32)
        ch = json.loads((d / "trajectories_channels.json").read_text())["channels"]
        tj[:, :, ch.index("x_rel_m")] /= 50.0
        tj[:, :, ch.index("y_rel_m")] /= 50.0
        if target_deposit not in DEPOSIT_CHANNELS or DEPOSIT_CHANNELS[target_deposit] not in ch:
            raise ValueError(f"target_deposit={target_deposit!r}: channel not in the data (regenerate with generate.py)")
        self.target_deposit = target_deposit
        self.crop_track_channels = [c for c in ch if c.startswith(CROP_TRACK_PREFIX)]
        for c in ["ext_deposit", "c_central", "c_hair", "ext_deposit_obs"] + self.crop_track_channels:
            if c not in ch:
                continue
            k = ch.index(c)
            v = tj[tr][:, :, k]
            ref = np.median(v[v > 0]) if (v > 0).any() else 1.0
            tj[:, :, k] = np.log1p(np.maximum(tj[:, :, k], 0) / ref)
        mu = tj[tr].mean(axis=(0, 1))
        sdv = tj[tr].std(axis=(0, 1)) + 1e-6
        self.traj_full = np.ascontiguousarray(((tj - mu) / sdv).transpose(0, 2, 1)).astype(np.float32)
        self.traj_channels = ch
        self.set_target_view(drop=())
        # ---- targets
        self.y_obs = m["log_conc_obs"].astype(np.float32)
        self.y_true = m["log_conc_true"].astype(np.float32)
        self.cens = m["is_censored"].astype(bool)
        self.log_lod = np.log(m["lod"]).astype(np.float32)
        bad = np.abs(self.y_obs[self.cens] - self.log_lod[self.cens]).max() if self.cens.any() else 0
        if bad > 1e-4:
            raise ValueError("metadata: log_conc_obs != log(lod) on censored rows")
        log(f"  data: N={self.n}, patches {self.patches.shape} {self.patches.dtype} {self.patch_channels}, "
            f"trajectories {self.traj.shape} (as [N, C, T]), tabular {self.tab_names}")
        log(f"  split by block: train {len(self.split.train)} (blocks "
            f"{sorted(set(m['block'][self.split.train].astype(int).tolist()))}), val {len(self.split.val)}, "
            f"test {len(self.split.test)} ; censored in train {self.cens[tr].mean():.0%}")

    def set_target_view(self, drop=()):
        """Target view = trajectory channels minus `drop` (e.g. PRIVILEGED_CHANNELS), with
        one deposit channel only: the one chosen by target_deposit."""
        other = [c for k, c in DEPOSIT_CHANNELS.items() if k != self.target_deposit]
        keep = [k for k, c in enumerate(self.traj_channels) if c not in drop and c not in other]
        self.target_channels = [self.traj_channels[k] for k in keep]
        self.traj = np.ascontiguousarray(self.traj_full[:, keep, :])

    @staticmethod
    def _std(arr, idx, mean, sd):
        order = np.argsort(idx)                     # memory map: read in increasing order
        x = np.empty((len(idx),) + arr.shape[1:], np.float32)
        x[order] = arr[np.asarray(idx)[order]]
        x = torch.from_numpy(x)
        return (x - torch.from_numpy(mean)[None, :, None, None]) / torch.from_numpy(sd)[None, :, None, None]

    def batch(self, idx):
        """(context patch, tabular, target trajectory); the patch is a tuple
        (fine, coarse) when use_coarse is set."""
        p = self._std(self.patches, idx, self.p_mean, self.p_std)
        if self.use_coarse:
            p = (p, self._std(self.coarse, idx, self.c_mean, self.c_std))
        return (p, torch.from_numpy(self.tab[idx]), torch.from_numpy(self.traj[idx]))
